// Integrate compact Rayleigh tensors and the precomputed aerosol source.
// The coarse pass marks sensitive traces. The refinement pass reuses all other rays.

int w = thread_position_in_grid.x, r = thread_position_in_grid.y;
if (w >= W)
    return;
int nr = offsets_shape[0] - 1;
bool retry = false;
if (REFINE && !prior_flags[r * W + w]) {
    for (int j = 0; j < 5; ++j)
        weighted[(j * nr + r) * W + w] = coarse[(j * nr + r) * W + w];
    return;
}
int cell = 0;
if (REFINE) {
    int hi = cell_off_shape[0] - 1;
    while (cell + 1 < hi) {
        int mid = (cell + hi) / 2;
        if (cell_off[mid] <= r)
            cell = mid;
        else
            hi = mid;
    }
}
auto ray = rays + 29 * r;
float3 dl = load3(ray + 6);
float3 b0 = load3(ray + 12), b1 = load3(ray + 15), b2 = load3(ray + 18);
float4 pu = float4(1.f - dl * dl, -dl.x * dl.z);
float trace_pu = (pu.x + pu.y) + pu.z;
float4 total(0.f), correction(0.f);
float mix = phys[4], iso = (1.f - mix) / 3.f;
float4 ext = float4(extinction[w], extinction[W + w], extinction[2 * W + w], extinction[3 * W + w]);
float ext4 = extinction[4 * W + w];
float ext5 = STRATO ? extinction[5 * W + w] : 0.f;
float prefix = 0.f, compensation = 0.f;
int theta0 = 0, phi_prev = -1, angular_base = -1;
float4 theta_w(0.f), mer[4], h_a(0.f);
if (ANG) {
    float x = fast::atan2(ray[9], ray[5]) * (float(ANG) / 3.14159265358979323846f);
    theta0 = clamp(int(x), 1, max(1, ANG - 2)) - 1;
    theta_w = cubic_weights(x - float(theta0 + 1));
}
int prev_base = -1;
float4 rm0(0.f), rm1(0.f), rm2(0.f), rm3(0.f), hr_cell(0.f), isotropic(0.f);
bool l0 = false, l1 = false;
auto pt4 = (device const float4 *)points;

int seg0 = offsets[r], seg1 = offsets[r + 1];
for (int seg = seg0; seg < seg1; ++seg) {
    float base_depth = prefix - compensation;
    if (NONNEG_EXT && base_depth >= 92.f)
        break;
    int n_base = seg * NQ;
    bool dead = false;
    for (int kq = 0; kq < NQ; ++kq) {
        int n = n_base + kq;
        float4 p0 = pt4[3 * n];
        float4 p1 = pt4[3 * n + 1];
        float depth = base_depth + (dot(ext, p1) + ext4 * p0.w + (STRATO ? ext5 * st_acc[n] : 0.f));
        if (NONNEG_EXT && depth >= 92.f) {
            dead = true;
            break;
        }
        float att = ftz(p0.x * ftz(fast::exp(-depth)));
        if (att == 0.f)
            continue;

        int raw_c0 = c0cp[2 * n];
        bool out_air = EXTENDED && ((raw_c0 & 0x20000000) != 0);
        bool out_low = EXTENDED && ((raw_c0 & 0x40000000) != 0);
        if (out_air && out_low)
            continue;
        int base = EXTENDED ? (raw_c0 & 0x1FFFFFFF) : raw_c0;
        // Cache the four tensors while the spatial stencil stays in the same cell.
        if (base != prev_base) {
            int ir = base / NC;
            constexpr int JR = 4 * W;
            auto fr = src_rayleigh + base * JR + w;
            rm0 = float4(fr[0], fr[JR], fr[NC * JR], fr[(NC + 1) * JR]);
            auto fr1 = fr + W;
            rm1 = float4(fr1[0], fr1[JR], fr1[NC * JR], fr1[(NC + 1) * JR]);
            auto fr2 = fr + 2 * W;
            rm2 = float4(fr2[0], fr2[JR], fr2[NC * JR], fr2[(NC + 1) * JR]);
            auto fr3 = fr + 3 * W;
            rm3 = float4(fr3[0], fr3[JR], fr3[NC * JR], fr3[(NC + 1) * JR]);
            hr_cell =
                float4(densities[2 * ir], densities[2 * ir], densities[2 * ir + 2], densities[2 * ir + 2]);
            isotropic = ftz(iso * ((rm0 + rm1) + rm2));
            l0 = live_map[ir] >= 0;
            l1 = live_map[ir + 1] >= 0;
            prev_base = base;
        }
        float4 hr = out_air ? float4(0.f) : hr_cell;
        bool nl0 = l0 && !out_low;
        bool nl1 = l1 && !out_low;

        float4 aer(0.f);
        float4 saer(0.f);
        // Use the angular grid when present, otherwise read the visitor records.
        if (ANG && (nl0 || nl1)) {
            float cp = as_type<float>(c0cp[2 * n + 1]);
            float x = fast::acos(clamp(cp, -1.f, 1.f)) * (float(ANG) / 3.14159265358979323846f);
            int ip = clamp(int(x), 1, max(1, ANG - 2)) - 1;
            if (base != angular_base || ip != phi_prev) {
                int ir = base / NC;
                h_a = float4(l0 ? densities[2 * ir + 1] : 0.f, l0 ? densities[2 * ir + 1] : 0.f,
                             l1 ? densities[2 * ir + 3] : 0.f, l1 ? densities[2 * ir + 3] : 0.f);
                for (int j = 0; j < 4; ++j) {
                    float4 acc(0.f);
                    for (int i = 0; i < 4; ++i) {
                        auto a = aero + (((theta0 + i) * (ANG + 1) + ip + j) * size_t(NS) + base) * W + w;
                        float4 corner = float4(a[0], a[W], a[NC * W], a[(NC + 1) * W]);
                        acc = fma(float4(theta_w[i]), corner, acc);
                    }
                    mer[j] = acc;
                }
                angular_base = base;
                phi_prev = ip;
            }
            float4 v = cubic_weights(x - float(ip + 1));
            aer = h_a * (v.x * mer[0] + v.y * mer[1] + v.z * mer[2] + v.w * mer[3]);
        } else if (!ANG) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            if (nl0 || nl1) {
                constexpr uint AERO_W = STRATO_SEP ? uint(2 * WP) : uint(WP);
                auto iv = inv_slot + 4 * n;
                if (nl0) {
                    uint i0 = uint(iv[0]) * AERO_W + uint(w);
                    uint i1 = uint(iv[1]) * AERO_W + uint(w);
                    a0 = aero[i0];
                    a1 = aero[i1];
                    if (STRATO_SEP) {
                        s0 = aero[i0 + uint(WP)];
                        s1 = aero[i1 + uint(WP)];
                    }
                }
                if (nl1) {
                    uint i2 = uint(iv[2]) * AERO_W + uint(w);
                    uint i3 = uint(iv[3]) * AERO_W + uint(w);
                    a2 = aero[i2];
                    a3 = aero[i3];
                    if (STRATO_SEP) {
                        s2 = aero[i2 + uint(WP)];
                        s3 = aero[i3 + uint(WP)];
                    }
                }
            }
            aer = float4(a0, a1, a2, a3);
            if (STRATO_SEP)
                saer = float4(s0, s1, s2, s3);
        }
        float ah = p0.y, ac = p0.z;
        float4 weight = float4(1.f - ah, 1.f - ah, ah, ah) * float4(1.f - ac, ac, 1.f - ac, ac);

        float4 p2 = pt4[3 * n + 2];
        float2 axis = p2.xy;
        float cs = p2.z, sn = p2.w;
        float r0 = dot(b0.xy, axis), r1 = dot(b1.xy, axis), r2 = dot(b2.xy, axis);
        float3 k0 =
            float3(fma(-cs, r0, b0.z * sn), fma(b0.x, axis.y, -b0.y * axis.x), fma(sn, r0, b0.z * cs));
        float3 k1 =
            float3(fma(-cs, r1, b1.z * sn), fma(b1.x, axis.y, -b1.y * axis.x), fma(sn, r1, b1.z * cs));
        float3 k2 =
            float3(fma(-cs, r2, b2.z * sn), fma(b2.x, axis.y, -b2.y * axis.x), fma(sn, r2, b2.z * cs));

        float4 t0 = rotation(k0, k0), t1 = rotation(k1, k1), t2 = rotation(k2, k2), t3 = rotation(k0, k2);
        float4 trrot = (t0 + t1) + t2;
        float4 aer_tot = STRATO_SEP ? (aer + saer) : aer;
        float4 isot = hr * isotropic + 0.5f * aer_tot;
        float4 trace =
            hr * mix * (trrot.x * rm0 + trrot.y * rm1 + trrot.z * rm2 + trrot.w * rm3) + isot * trace_pu;
        float4 val;
        if (any((abs(trace) < 1e-32f) & ((abs(rm0) + abs(rm1) + abs(rm2) + abs(rm3) + abs(aer) +
                                          (STRATO_SEP ? abs(saer) : float4(0.f))) > 0.f))) {
            trace = float4(0.f);
            for (int k = 0; k < 4; ++k) {
                float4 t = k == 0 ? t0 : k == 1 ? t1 : k == 2 ? t2 : t3;
                float4 rot = ftz(t.x * rm0);
                rot = ftz(rot + ftz(t.y * rm1));
                rot = ftz(rot + ftz(t.z * rm2));
                rot = ftz(rot + ftz(t.w * rm3));
                float4 tensor = ftz(hr * ftz(ftz(mix * rot) + ftz(isotropic * pu[k])));
                tensor = ftz(tensor + ftz(0.5f * ftz(aer * pu[k])));
                if (STRATO_SEP)
                    tensor = ftz(tensor + ftz(0.5f * ftz(saer * pu[k])));
                float4 linear = ftz(weight * tensor);
                val[k] = ((linear.x + linear.y) + linear.z) + linear.w;
                if (k < 3)
                    trace += tensor;
            }
        } else {
            float4 ww = weight * hr;
            float4 mixed = mix * float4(dot(ww, rm0), dot(ww, rm1), dot(ww, rm2), dot(ww, rm3));
            val = float4(dot(t0, mixed), dot(t1, mixed), dot(t2, mixed), dot(t3, mixed)) +
                  pu * dot(weight, isot);
        }
        // A small trace relative to its terms can change sign under rounding.
        float4 strength = hr * (abs(rm0) + abs(rm1) + abs(rm2) + 2.f * abs(rm3));
        float4 magnitude = strength + abs(aer) + (STRATO_SEP ? abs(saer) : float4(0.f));
        bool4 sensitive =
            (abs(trace) <= (ANG ? 0.001f : 0x1p-16f) * magnitude) & (magnitude > 0.f) & (weight > 0.f);
        bool4 omitted = out_low ? bool4(false) : (bool4(!l0, !l0, !l1, !l1) & (weight > 0.f));
        if (BOUNDS && any(omitted)) {
            // Each unsorted SH contribution is bounded by 2^-23 times
            // its local Rayleigh coefficient scale. Inspect cancellation.
            float total_strength = dot(weight, select(float4(0.f), strength, omitted));
            float signal = max(max(abs(val.x), abs(val.y)), max(abs(val.z), abs(val.w)));
            if (total_strength > 0.f && signal < 0.01f * total_strength)
                sensitive |= omitted;
        }
        if (any(sensitive)) {
            if (!REFINE) {
                retry = true;
            } else {
                auto f = frame + 14 * cell;
                float base_t = EXTENDED ? 0.f : intervals[2 * seg], span_t = intervals[2 * seg + 1];
                float u = quad[2 * kq], v = span_t > 0.f ? u : 1.f - u;
                float t = fma(span_t, v * v, base_t);
                float3 d = load3(ray + 3);
                float3 pos = fma(float3(t), d, EXTENDED ? load3(seg_ext + 11 * seg) : load3(ray));
                float rho = length(pos.xy);
                if (rho > 1e-12f) {
                    bool xmajor = abs(pos.x) >= abs(pos.y);
                    float major = xmajor ? pos.x : pos.y, minor = xmajor ? pos.y : pos.x;
                    float z = minor / major, z2 = z * z, rt = sqrt(1.f + z2);
                    float vmaj = copysign(1.f - z2 / (rt * (rt + 1.f)), major);
                    float vmin = copysign(abs(z) / rt, minor);
                    axis = xmajor ? float2(vmaj, vmin) : float2(vmin, vmaj);
                }
                float a = precise::atan2(rho, pos.z);
                float a0 = angles[base % NC], da = angles[base % NC + 1] - a0;
                float ang = a0 + clamp((a - a0) / da, 0.f, 1.f) * da;
                float ss = precise::sin(ang), cc = precise::cos(ang);
                float3 q0(-cc * axis.x, -cc * axis.y, ss);
                float3 q1(axis.y, -axis.x, 0.f);
                float3 q2(ss * axis.x, ss * axis.y, cc);
                float3 x0 = reference_row(load3(f + 3), dl.x, d, q0, q1, q2);
                float3 x1 = reference_row(load3(f + 6), dl.y, d, q0, q1, q2);
                float3 x2 = reference_row(load3(f + 9), dl.z, d, q0, q1, q2);
                float4 rot[3] = {rotation(x0, x0), rotation(x1, x1), rotation(x2, x2)};
                float cp = ray[9] > 1e-12f ? clamp((d.x * axis.x + d.y * axis.y) / ray[9], -1.f, 1.f) : 1.f;
                constexpr int K = (L + 1) * (L + 2) / 2;
                for (int j = 0; j < 4; ++j)
                    if (sensitive[j]) {
                        int corner = base + (j / 2) * NC + (j % 2);
                        float av = 0.f;
                        float sav = 0.f;
                        if (!out_low) {
                            auto sh = raw_sh + size_t(corner) * K * W + w;
                            float den = densities[2 * (corner / NC) + 1];
                            av = den == 0.f
                                     ? 0.f
                                     : ftz(den * reference_sh<L, W>(sh,
                                                                    basis_table + int(polar[2 * r]) * K * 4,
                                                                    polar[2 * r + 1], cp));
                            if (STRATO_SEP) {
                                auto sh2 = raw_sh + size_t(NS + corner) * K * W + w;
                                int nh = NS / NC;
                                float sden = densities[2 * (nh + corner / NC) + 1];
                                sav = sden == 0.f
                                          ? 0.f
                                          : ftz(sden * reference_sh<L, W>(
                                                           sh2, basis_table + int(polar[2 * r]) * K * 4,
                                                           polar[2 * r + 1], cp));
                            }
                        }
                        float tr = 0.f;
                        for (int k = 0; k < 3; ++k) {
                            float4 a = rot[k];
                            float rotval = ((a.x * rm0[j] + a.y * rm1[j]) + a.z * rm2[j]) + a.w * rm3[j];
                            float rayval = hr[j] * (mix * rotval + isotropic[j] * pu[k]);
                            float tv = rayval + (av * pu[k]) * 0.5f;
                            if (STRATO_SEP)
                                tv += (sav * pu[k]) * 0.5f;
                            tr += tv;
                        }
                        if (ANG || omitted[j]) {
                            float diff = (av - aer[j]) + (STRATO_SEP ? (sav - saer[j]) : 0.f);
                            val += (0.5f * (diff * pu)) * weight[j];
                        }
                        trace[j] = tr;
                    }
            }
        }
        bool4 valid = trace >= 0x1p-126f;
        float scale = 1.f;
        // Use a logarithmic blend only over corners with positive normal traces.
        if (all(valid)) {
            float4 lg = weight * fast::log2(trace);
            float4 am4 = ftz(weight * trace);
            float am = ((am4.x + am4.y) + am4.z) + am4.w;
            float logs = ((lg.x + lg.y) + lg.z) + lg.w;
            scale = am >= 0x1p-126f ? fast::exp2(logs - fast::log2(am)) : 1.f;
        } else if (any(valid)) {
            float4 tr = select(float4(1.f), trace, valid);
            float4 wg4 = select(float4(0.f), weight, valid);
            float4 lg = wg4 * fast::log2(tr);
            float4 am4 = ftz(wg4 * tr);
            float wg = ((wg4.x + wg4.y) + wg4.z) + wg4.w;
            float am = ((am4.x + am4.y) + am4.z) + am4.w;
            float logs = ((lg.x + lg.y) + lg.z) + lg.w;
            scale = wg > 0.f && am >= 0x1p-126f ? fast::exp2(logs - wg * fast::log2(am / wg)) : 1.f;
        }
        float4 y = ftz(ftz(ftz(val * scale) * att) - correction);
        float4 updated = ftz(total + y);
        correction = ftz(ftz(updated - total) - y);
        total = updated;
    }
    if (dead)
        break;
    if (seg + 1 < seg1) {
        constexpr int NSEG = STRATO ? 6 : 5;
        auto a = segment_sum + NSEG * seg;
        float piece = dot(ext, load4(a)) + ext4 * a[4] + (STRATO ? ext5 * a[5] : 0.f);
        float y = piece - compensation;
        float t = prefix + y;
        compensation = (t - prefix) - y;
        prefix = t;
    }
}
if (BD && end_index[r] >= 0) {
    int i = end_index[r] * W + w;
    float frac = ray[27];
    float e = (1.f - frac) * boundary[i] + frac * boundary[i + W];
    float depth = dot(load4(ray + 22), ext) + ray[26] * ext4 + (STRATO ? ray[28] * ext5 : 0.f);
    total += ftz(0.5f * ftz((e * exp(-depth)) * pu));
}
if (!REFINE)
    flags[r * W + w] = int(retry);
float weight = ray[21];
for (int k = 0; k < 4; ++k)
    weighted[(k * nr + r) * W + w] = total[k] * weight;
weighted[(4 * nr + r) * W + w] = ((total.x + total.y) + total.z) * weight;
