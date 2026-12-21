// Integrate first light, solar attenuation and the Simpson prefix together.
// Each 16-lane half of the SIMD group traces one ray. Both halves step through
// the same shuffle sequence even if a segment is empty on one side.

uint tid = thread_position_in_grid.x;
int nr = ro_shape[0] - 1;
int raw_r = int(tid >> 4);
int local = int(tid & 15u);
int base_lane = int(thread_index_in_simdgroup & 16u);
int r = min(raw_r, nr - 1);

int left = 0, right = co_shape[0] - 1;
while (left + 1 < right) {
    int mid = (left + right) >> 1;
    if (co[mid] <= r)
        left = mid;
    else
        right = mid;
}
auto f = frames + 14 * left;
auto ray = compact + 9 * r;

float3 p = load3(f);
float3 d = load3(ray);
float3 dl = load3(ray + 3);
float pd = ray[7];
float h0 = f[12];
float cyl0 = f[13];
float pd_xy = fma(p.x, d.x, p.y * d.y);
float dxy2 = dot(d.xy, d.xy);
float top = phys[0];
float mix = phys[4];
float iso = (1.f - mix) / 3.f;
float aer_g = phys[5];
float weight = ray[8];
int sb = shadow[2 * r];
int se = shadow[2 * r + 1];

float4 pu = float4(1.f - dl * dl, -dl.x * dl.z);
float3 u_vec = float3(f[5], f[8], f[11]);
float sun_dot = (dl.x * u_vec.x + dl.y * u_vec.y) + dl.z * u_vec.z;
float3 sv = u_vec - dl * sun_dot;
float4 direct = 0.5f * (pu - float4(sv.x * sv.x, sv.y * sv.y, sv.z * sv.z, sv.x * sv.z));
float4 ray_pol = (mix * 0.11936620731892151f) * direct + ((1.f - mix) * 0.039788735772973836f) * pu;

float3 b0 = float3(0.f), b1 = float3(0.f), b2 = float3(0.f);
if (GROUND) {
    b0 = load3(f + 3) - dl.x * d;
    b1 = load3(f + 6) - dl.y * d;
    b2 = load3(f + 9) - dl.z * d;
}

float g2 = aer_g * aer_g;
float hg_num = (1.f - g2) * 0.07957747154594767f;
float phase = hg_phase(d.z, aer_g, g2, hg_num);

float4 ext03[WG];
float ext4[WG];
float ext5[WG];
float asca_w[WG];
float st_sca_w[WG];
float sphase[WG];
float prefix[WG];
float comp[WG];
float4 total[WG];
float4 correction[WG];
for (int g = 0; g < WG; ++g) {
    int w = g * 16 + local;
    if (w < W) {
        ext03[g] = float4(extinction[w], extinction[W + w], extinction[2 * W + w], extinction[3 * W + w]);
        ext4[g] = extinction[4 * W + w];
        ext5[g] = STRATO ? extinction[5 * W + w] : 0.f;
        asca_w[g] = asca[w];
        st_sca_w[g] = STRATO ? asca[W + w] : 0.f;
        sphase[g] = STRATO ? strato_mie_phase(d.z, w, st_phase, W) : 0.f;
    } else {
        ext03[g] = float4(0.f);
        ext4[g] = 0.f;
        ext5[g] = 0.f;
        asca_w[g] = 0.f;
        st_sca_w[g] = 0.f;
        sphase[g] = 0.f;
    }
    prefix[g] = 0.f;
    comp[g] = 0.f;
    total[g] = float4(0.f);
    correction[g] = float4(0.f);
}

int seg0 = ro[r], seg1 = ro[r + 1];
int nseg = seg1 - seg0;
int max_nseg = simd_max(nseg);

// Keep both rays in the SIMD group active through the longer sequence of segments.
for (int s_idx = 0; s_idx < max_nseg; ++s_idx) {
    bool active_seg = s_idx < nseg;
    int seg = active_seg ? (seg0 + s_idx) : 0;
    float3 a_pos = (EXTENDED && active_seg) ? load3(seg_ext + 11 * seg) : p;
    float s_h0 = (EXTENDED && active_seg) ? seg_ext[11 * seg + 3] : h0;
    float s_pd = (EXTENDED && active_seg) ? seg_ext[11 * seg + 4] : pd;
    float s_cyl0 = (EXTENDED && active_seg) ? seg_ext[11 * seg + 5] : cyl0;
    float s_pd_xy = (EXTENDED && active_seg) ? seg_ext[11 * seg + 6] : pd_xy;
    float shell = (EXTENDED && active_seg) ? seg_ext[11 * seg + 7] : 0.f;
    float base = active_seg ? (EXTENDED ? 0.f : intervals[2 * seg]) : 0.f;
    float span = active_seg ? intervals[2 * seg + 1] : 0.f;
    float width = abs(span);
    bool lower = span > 0.f;
    float start = lower ? base : base + span;

    float4 carry03(0.f);
    float carry4 = 0.f;
    float carry_st = 0.f;
    // An extra endpoint at k == NQ closes the final Simpson panel.
    for (int first_k = 0; first_k <= NQ; first_k += 16) {
        int k = first_k + local;
        float u = k < NQ ? quad[2 * k] : 1.f;
        float old_u = k == 0 ? 0.f : (k <= NQ ? quad[2 * (k - 1)] : 1.f);
        float v = lower ? u : 1.f - u;
        float f_cur = lower ? u * u : u * (2.f - u);
        float old_f = lower ? old_u * old_u : old_u * (2.f - old_u);
        float t = fma(span, v * v, base);
        float h = active_seg ? path_altitude<EXTENDED>(t, s_pd, s_h0, shell, top) : 0.f;
        if (EXTENDED && active_seg && k == NQ)
            h = endpoint_support_height(seg_ext[11 * seg + 10], seg_ext[11 * seg + 9], phys);
        Density now =
            active_seg ? density<MASK, LAYER, NT, EXTENDED>(h, tab, phys, aer) : Density{float4(0.f), 0.f};
        float now_st = (STRATO && active_seg) ? strato_density<EXTENDED>(h, phys) : 0.f;
        float tm = fma(width, 0.5f * (old_f + f_cur), start);
        float hm = active_seg ? path_altitude<EXTENDED>(tm, s_pd, s_h0, shell, top) : 0.f;
        Density mid =
            active_seg ? density<MASK, LAYER, NT, EXTENDED>(hm, tab, phys, aer) : Density{float4(0.f), 0.f};
        float mid_st = (STRATO && active_seg) ? strato_density<EXTENDED>(hm, phys) : 0.f;
        float panel = (f_cur - old_f) * width / 6.f;

        Density old = {simd_shuffle_up(now.p, 1), simd_shuffle_up(now.o4, 1)};
        float old_st = STRATO ? simd_shuffle_up(now_st, 1) : 0.f;
        if (local == 0) {
            float last_v = lower ? old_u : 1.f - old_u;
            float pt_t = (lower || k > 0) ? fma(span, last_v * last_v, base) : start;
            float ho = active_seg ? path_altitude<EXTENDED>(pt_t, s_pd, s_h0, shell, top) : 0.f;
            if (EXTENDED && active_seg && k == 0)
                ho = endpoint_support_height(seg_ext[11 * seg + 8], seg_ext[11 * seg + 9], phys);
            old = active_seg ? density<MASK, LAYER, NT, EXTENDED>(ho, tab, phys, aer)
                             : Density{float4(0.f), 0.f};
            if (STRATO)
                old_st = active_seg ? strato_density<EXTENDED>(ho, phys) : 0.f;
        }
        float4 acc03 = panel * ((old.p + now.p) + 4.f * mid.p);
        float acc4 = panel * ((old.o4 + now.o4) + 4.f * mid.o4);
        float acc_st = STRATO ? panel * ((old_st + now_st) + 4.f * mid_st) : 0.f;
        for (ushort stride = 1; stride < 16; stride *= 2) {
            float4 v03 = simd_shuffle_up(acc03, stride);
            float v4 = simd_shuffle_up(acc4, stride);
            float vst = STRATO ? simd_shuffle_up(acc_st, stride) : 0.f;
            if (local >= stride) {
                acc03 += v03;
                acc4 += v4;
                if (STRATO)
                    acc_st += vst;
            }
        }
        acc03 += carry03;
        acc4 += carry4;
        if (STRATO)
            acc_st += carry_st;

        int node = s_idx * NQ + k;
        bool active_node = active_seg && k < NQ;
        bool is_lit = active_node && !(sb <= node && node < se);
        float3 pos = active_node ? fma(float3(t), d, a_pos) : float3(0.f);
        float4 sc03(0.f);
        float sc4 = 0.f;
        float sc_st = 0.f;
        if (is_lit) {
            float td = sqrt(max(0.f, h * (12742.f + h)));
            float numer = pos.z + td;
            if (pos.z < 0.f && td > 0.f) {
                float cyl = fma(t, fma(t, dxy2, 2.f * s_pd_xy), s_cyl0);
                numer = cyl / (td - pos.z);
            }
            float x_sun = sqrt(clamp(numer / ((6371.f + h) + td), 0.f, 1.f));
            int ih = bracket(sun_h, NSH, h);
            float ar = (h - sun_h[ih]) / (sun_h[ih + 1] - sun_h[ih]);
            float fx = x_sun * float(NSX - 1);
            int ic = clamp(int(fx), 0, NSX - 2);
            float br = fx - float(ic);
            float w00 = (1.f - ar) * (1.f - br);
            float w10 = ar * (1.f - br);
            float w01 = (1.f - ar) * br;
            float w11 = ar * br;
            constexpr int NSC = STRATO ? 6 : 5;
            auto s00 = sun_col + (ih * NSX + ic) * NSC;
            auto s10 = sun_col + ((ih + 1) * NSX + ic) * NSC;
            auto s01 = sun_col + (ih * NSX + ic + 1) * NSC;
            auto s11 = sun_col + ((ih + 1) * NSX + ic + 1) * NSC;
            sc03 = w00 * load4(s00) + w10 * load4(s10) + w01 * load4(s01) + w11 * load4(s11);
            sc4 = w00 * s00[4] + w10 * s10[4] + w01 * s01[4] + w11 * s11[4];
            if (STRATO) {
                sc_st = w00 * s00[5] + w10 * s10[5] + w01 * s01[5] + w11 * s11[5];
            }
        }

        int base_cell = 0;
        int has_g = 0;
        float4 sw(0.f);
        float2 axis(1.f, 0.f);
        float sn = 0.f, cs = 1.f;
        if (GROUND && active_node) {
            float rho = length(pos.xy);
            float ang = precise::atan2(rho, pos.z);
            int gi = bracket(hg, NH, h);
            int gj = bracket(cg, NC, ang);
            base_cell = gi * NC + gj;
            has_g = cell_gflag[base_cell];
            if (has_g) {
                float ah = clamp((h - hg[gi]) / (hg[gi + 1] - hg[gi]), 0.f, 1.f);
                float ac = clamp((ang - cg[gj]) / (cg[gj + 1] - cg[gj]), 0.f, 1.f);
                sw = float4(1.f - ah, 1.f - ah, ah, ah) * float4(1.f - ac, ac, 1.f - ac, ac);
                axis = azimuth(pos.xy, rho);
                float r_ang = cg[gj] + ac * (cg[gj + 1] - cg[gj]);
                sn = precise::sin(r_ang);
                cs = precise::cos(r_ang);
            }
        }
        bool has_scat = !EXTENDED || now.p.x != 0.f || now.p.y != 0.f || now_st != 0.f;
        bool need_node = has_scat && (GROUND ? (is_lit || has_g != 0) : is_lit);
        float ds = need_node ? (2.f * (width * v) * quad[2 * k + 1]) : 0.f;

        // Visit the union of active node indices. Each half still reads its own ray.
        uint vote = uint(simd_vote::vote_t(simd_ballot(need_node)));
        uint lit_mask = (vote >> base_lane) & 0xFFFFu;
        uint both_lit = (vote | (vote >> 16)) & 0xFFFFu;
        while (both_lit) {
            int j = ctz(both_lit);
            both_lit &= both_lit - 1u;
            ushort src = ushort(base_lane + j);
            float n_ds = simd_shuffle(ds, src);
            float4 n_acc03 = simd_shuffle(acc03, src);
            float n_acc4 = simd_shuffle(acc4, src);
            float n_acc_st = STRATO ? simd_shuffle(acc_st, src) : 0.f;
            float4 n_sc03 = simd_shuffle(sc03, src);
            float n_sc4 = simd_shuffle(sc4, src);
            float n_sc_st = STRATO ? simd_shuffle(sc_st, src) : 0.f;
            float n_air = simd_shuffle(now.p.x, src);
            float n_aer = simd_shuffle(now.p.y, src);
            float n_st = STRATO ? simd_shuffle(now_st, src) : 0.f;
            int n_lit = GROUND ? simd_shuffle(int(is_lit), src) : 1;
            int n_has_g = GROUND ? simd_shuffle(has_g, src) : 0;
            int n_base = GROUND ? simd_shuffle(base_cell, src) : 0;
            float4 n_sw = GROUND ? simd_shuffle(sw, src) : float4(0.f);
            float2 n_axis = GROUND ? simd_shuffle(axis, src) : float2(1.f, 0.f);
            float n_sn = GROUND ? simd_shuffle(sn, src) : 0.f;
            float n_cs = GROUND ? simd_shuffle(cs, src) : 1.f;

            if (lit_mask & (1u << j)) {
                float att_g[WG];
                bool any_att = false;
                for (int g = 0; g < WG; ++g) {
                    int w = g * 16 + local;
                    if (w < W) {
                        float depth = (prefix[g] - comp[g]) + (dot(ext03[g], n_acc03) + ext4[g] * n_acc4 +
                                                               (STRATO ? ext5[g] * n_acc_st : 0.f));
                        float att = ftz(n_ds * ftz(fast::exp(-depth)));
                        att_g[g] = att;
                        any_att |= (att != 0.f);
                    } else {
                        att_g[g] = 0.f;
                    }
                }
                float ga[WG];
                float sga[WG];
                for (int g = 0; g < WG; ++g) {
                    ga[g] = 0.f;
                    sga[g] = 0.f;
                }
                float4 t0(0.f), t1(0.f), t2(0.f), t3(0.f);
                if (GROUND && n_has_g) {
                    float3 q0(-n_cs * n_axis.x, -n_cs * n_axis.y, n_sn);
                    float3 q1(n_axis.y, -n_axis.x, 0.f);
                    float3 q2(n_sn * n_axis.x, n_sn * n_axis.y, n_cs);
                    if (n_aer != 0.f || (STRATO && n_st != 0.f)) {
                        float mu_g = scalar_dot3(d, q2);
                        float exd_g = scalar_dot3(d, q0);
                        float aey_g = abs(scalar_dot3(d, q1));
                        // Choose between the tabulated phase and the ground-direction quadrature.
                        if (HG_TABLE) {
                            if (any_att) {
                                int tk, pk;
                                float tw[6], pw[6];
                                float ta = precise::atan2(length(float2(exd_g, aey_g)), mu_g) *
                                           (float(HG_BINS) / 3.14159265358979323846f);
                                float pa = (aey_g == 0.f && exd_g == 0.f)
                                               ? 0.f
                                               : precise::atan2(aey_g, exd_g) *
                                                     (float(HG_BINS) / 3.14159265358979323846f);
                                hg_stencil(ta, tk, tw);
                                hg_stencil(pa, pk, pw);
                                for (int c = 0; c < 4; ++c) {
                                    int cc = n_base + (c / 2) * NC + (c % 2);
                                    int tidx = g_idx[cc];
                                    if (tidx >= 0) {
                                        size_t cell_off_t =
                                            ((size_t(tidx) * HG_NODES + tk) * HG_NODES + pk) * W;
                                        for (int g = 0; g < WG; ++g) {
                                            int w = g * 16 + local;
                                            if (w < W && att_g[g] != 0.f) {
                                                if (n_aer != 0.f) {
                                                    auto row = g_f0 + cell_off_t + w;
                                                    float gv_sum = 0.f;
                                                    for (int jj = 0; jj < 6; ++jj) {
                                                        float az_sum = 0.f;
                                                        for (int ii = 0; ii < 6; ++ii)
                                                            az_sum =
                                                                fma(pw[ii], row[(jj * HG_NODES + ii) * W],
                                                                    az_sum);
                                                        gv_sum = fma(tw[jj], az_sum, gv_sum);
                                                    }
                                                    ga[g] = fma(n_sw[c], gv_sum, ga[g]);
                                                }
                                                if (STRATO && n_st != 0.f) {
                                                    auto srow = g_f1 + cell_off_t + w;
                                                    float sgv_sum = 0.f;
                                                    for (int jj = 0; jj < 6; ++jj) {
                                                        float az_sum = 0.f;
                                                        for (int ii = 0; ii < 6; ++ii)
                                                            az_sum =
                                                                fma(pw[ii], srow[(jj * HG_NODES + ii) * W],
                                                                    az_sum);
                                                        sgv_sum = fma(tw[jj], az_sum, sgv_sum);
                                                    }
                                                    sga[g] = fma(n_sw[c], sgv_sum, sga[g]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            uint att_v = uint(simd_vote::vote_t(simd_ballot(any_att)));
                            if ((att_v >> base_lane) & 0xFFFFu) {
                                for (int c = 0; c < 4; ++c) {
                                    int cc = n_base + (c / 2) * NC + (c % 2);
                                    int j_start = g_idx[cc], j_end = g_idx[cc + 1];
                                    float swc = n_sw[c];
                                    for (int j0 = j_start; j0 < j_end; j0 += 16) {
                                        int jj = j0 + local;
                                        float ph = 0.f, u_p = 0.f, u_m = 0.f;
                                        if (jj < j_end) {
                                            auto gd = g_f0 + 3 * jj;
                                            float m0 = mu_g * gd[2] + exd_g * gd[0];
                                            float m1 = aey_g * gd[1];
                                            u_p = clamp(m0 + m1, -1.f, 1.f);
                                            u_m = clamp(m0 - m1, -1.f, 1.f);
                                            if (n_aer != 0.f)
                                                ph = 0.5f * (hg_phase(u_p, aer_g, g2, hg_num) +
                                                             hg_phase(u_m, aer_g, g2, hg_num));
                                        }
                                        int cnt = min(16, j_end - j0);
                                        for (int kk = 0; kk < cnt; ++kk) {
                                            float pk =
                                                n_aer != 0.f ? simd_shuffle(ph, ushort(base_lane + kk)) : 0.f;
                                            float wph = ftz(swc * pk);
                                            float upk = (STRATO && n_st != 0.f)
                                                            ? simd_shuffle(u_p, ushort(base_lane + kk))
                                                            : 0.f;
                                            float umk = (STRATO && n_st != 0.f)
                                                            ? simd_shuffle(u_m, ushort(base_lane + kk))
                                                            : 0.f;
                                            for (int g = 0; g < WG; ++g) {
                                                int w = g * 16 + local;
                                                if (w < W && att_g[g] != 0.f) {
                                                    float gvw = g_f1[(j0 + kk) * W + w];
                                                    if (n_aer != 0.f)
                                                        ga[g] = ftz(ga[g] + ftz(wph * gvw));
                                                    if (STRATO && n_st != 0.f) {
                                                        float sph =
                                                            0.5f *
                                                            (strato_mie_lut(upk, w, st_phase + 33 * W, W) +
                                                             strato_mie_lut(umk, w, st_phase + 33 * W, W));
                                                        sga[g] = ftz(sga[g] + ftz(ftz(swc * sph) * gvw));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (n_air != 0.f && any_att) {
                        float r0 = dot(b0.xy, n_axis), r1 = dot(b1.xy, n_axis), r2 = dot(b2.xy, n_axis);
                        float3 k0 = float3(fma(-n_cs, r0, b0.z * n_sn), fma(b0.x, n_axis.y, -b0.y * n_axis.x),
                                           fma(n_sn, r0, b0.z * n_cs));
                        float3 k1 = float3(fma(-n_cs, r1, b1.z * n_sn), fma(b1.x, n_axis.y, -b1.y * n_axis.x),
                                           fma(n_sn, r1, b1.z * n_cs));
                        float3 k2 = float3(fma(-n_cs, r2, b2.z * n_sn), fma(b2.x, n_axis.y, -b2.y * n_axis.x),
                                           fma(n_sn, r2, b2.z * n_cs));
                        t0 = rotation(k0, k0);
                        t1 = rotation(k1, k1);
                        t2 = rotation(k2, k2);
                        t3 = rotation(k0, k2);
                    }
                }
                for (int g = 0; g < WG; ++g) {
                    int w = g * 16 + local;
                    if (w < W && att_g[g] != 0.f) {
                        float opt =
                            dot(ext03[g], n_sc03) + ext4[g] * n_sc4 + (STRATO ? ext5[g] * n_sc_st : 0.f);
                        float sun = (!GROUND || n_lit) ? ftz(fast::exp(-opt)) : 0.f;
                        float ray_s = ftz(ftz(sun * n_air) * ext03[g].x);
                        float beam_s = ftz(ftz(n_aer * asca_w[g]) * ftz(ftz(sun * phase) + ga[g]));
                        float4 val = ftz(ftz(ray_s * ray_pol) + ftz(ftz(beam_s * pu) * 0.5f));
                        if (STRATO) {
                            float sbeam_s = ftz(ftz(n_st * st_sca_w[g]) * ftz(ftz(sun * sphase[g]) + sga[g]));
                            val = ftz(val + ftz(ftz(sbeam_s * pu) * 0.5f));
                        }
                        if (GROUND && n_has_g && n_air != 0.f) {
                            float4 rm(0.f);
                            for (int c = 0; c < 4; ++c) {
                                int cc = n_base + (c / 2) * NC + (c % 2);
                                auto gp = gm + (cc * 4) * W + w;
                                rm += n_sw[c] * float4(gp[0], gp[W], gp[2 * W], gp[3 * W]);
                            }
                            float tr = (rm.x + rm.y) + rm.z;
                            float iso_tr = ftz(iso * tr);
                            float4 rot(dot(t0, rm), dot(t1, rm), dot(t2, rm), dot(t3, rm));
                            val = ftz(val + ftz(n_air * ftz(ftz(mix * rot) + ftz(iso_tr * pu))));
                        }
                        float4 y = ftz(ftz(val * att_g[g]) - correction[g]);
                        float4 upd = ftz(total[g] + y);
                        correction[g] = ftz(ftz(upd - total[g]) - y);
                        total[g] = upd;
                    }
                }
            }
        }

        // Carry either this batch or the completed segment into the next prefix.
        if (first_k + 16 <= NQ) {
            ushort last_lane = ushort(base_lane + 15);
            carry03 = simd_shuffle(acc03, last_lane);
            carry4 = simd_shuffle(acc4, last_lane);
            if (STRATO)
                carry_st = simd_shuffle(acc_st, last_lane);
        }
        if (NQ >= first_k && NQ < first_k + 16) {
            ushort end_lane = ushort(base_lane + (NQ - first_k));
            float4 ssum03 = simd_shuffle(acc03, end_lane);
            float ssum4 = simd_shuffle(acc4, end_lane);
            float ssum_st = STRATO ? simd_shuffle(acc_st, end_lane) : 0.f;
            if (active_seg) {
                for (int g = 0; g < WG; ++g) {
                    int w = g * 16 + local;
                    if (w < W) {
                        float piece =
                            dot(ext03[g], ssum03) + ext4[g] * ssum4 + (STRATO ? ext5[g] * ssum_st : 0.f);
                        float y = piece - comp[g];
                        float t_sum = prefix[g] + y;
                        comp[g] = (t_sum - prefix[g]) - y;
                        prefix[g] = t_sum;
                    }
                }
            }
        }
    }
}

if (raw_r < nr) {
    for (int g = 0; g < WG; ++g) {
        int w = g * 16 + local;
        if (w < W) {
            float4 tot = total[g];
            if (BD && end_index[r] >= 0) {
                int idx = end_index[r] * W + w;
                auto eptr = ends + 7 * r;
                float frac = eptr[5];
                float e = (1.f - frac) * boundary[idx] + frac * boundary[idx + W];
                float depth =
                    dot(load4(eptr), ext03[g]) + eptr[4] * ext4[g] + (STRATO ? eptr[6] * ext5[g] : 0.f);
                tot += ftz(0.5f * ftz((e * exp(-depth)) * pu));
            }
            for (int k = 0; k < 4; ++k)
                weighted[(k * nr + r) * W + w] = tot[k] * weight;
            weighted[(4 * nr + r) * W + w] = ((tot.x + tot.y) + tot.z) * weight;
        }
    }
}
