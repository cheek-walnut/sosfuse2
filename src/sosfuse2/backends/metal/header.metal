// Shared Metal functions for transport and observer queries. The host substitutes
// NATIVE_FTZ after probing subnormal arithmetic on the active device.

#pragma clang fp contract(off)

inline float altitude(float t, float pd, float h0, float top) {
    float r0 = 6371.f + h0;
    float delta = t * fma(2.f, pd, t);
    float r = sqrt(max(0.f, fma(r0, r0, delta)));
    return clamp(h0 + delta / (r + r0), 0.f, top);
}

template <typename P> inline int bracket(P a, int n, float x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) >> 1;
        if (a[m] <= x)
            lo = m + 1;
        else
            hi = m;
    }
    return clamp(lo - 1, 0, n - 2);
}

struct Density {
    float4 p;
    float o4;
};
template <bool extended> inline float path_altitude(float t, float pd, float offset, float shell, float top) {
    if (!extended)
        return altitude(t, pd, offset, top);
    float r0 = (6371.f + shell) + offset;
    float delta = t * fma(2.f, pd, t);
    float r = sqrt(max(0.f, fma(r0, r0, delta)));
    float relative_h = offset + delta / (r + r0);
    return clamp(shell + relative_h, 0.f, top);
}
template <typename P> inline float endpoint_support_height(float h, float inside_h, P phys) {
    if (h >= phys[11] && h <= phys[12])
        h = inside_h > phys[9] ? phys[12] : phys[9];
    if (h >= phys[13] && h <= phys[14])
        h = inside_h > phys[10] ? phys[14] : phys[10];
    return h;
}
template <int mask, bool layer, int nt, bool extended, typename T, typename P, typename A>
inline Density density(float h, T tab, P phys, A aer) {
    bool out_air = extended && (h > phys[10]);
    bool out_low = extended && (h > phys[9]);
    if (out_air && out_low)
        return {float4(0.f), 0.f};
    float x = h * phys[1];
    int j = min(int(x), nt - 2);
    float f = x - float(j);
    auto a = tab + 3 * j;
    float air = out_air ? 0.f : (mask & 1 ? fma(f, a[3] - a[0], a[0]) : fast::exp(-0.125f * h));
    if (out_low)
        return {float4(air, 0.f, 0.f, 0.f), 0.f};
    float o3 = mask & 2 ? fma(f, a[4] - a[1], a[1]) : max(0.f, 1.f - abs(h - 25.f) / 15.f);
    float no2 = fma(f, a[5] - a[2], a[2]);
    float aerosol;
    if (layer) {
        float z = clamp((h - aer[0]) * aer[1], 0.f, 1.f);
        float blend = z * z * (3.f - 2.f * z);
        aerosol = (aer[2] * exp(-h * aer[3])) * (1.f - blend) +
                  (aer[4] * exp(-(max(h, aer[0]) - aer[6]) * aer[5])) * blend;
    } else {
        aerosol = fast::exp(-h * phys[2]);
    }
    float norm = air * phys[3];
    return {float4(air, aerosol, o3, no2), norm * norm};
}
template <typename P> inline float3 load3(P v) {
    return float3(v[0], v[1], v[2]);
}
template <typename P> inline float4 load4(P v) {
    return float4(v[0], v[1], v[2], v[3]);
}
inline void store4(device float *v, float4 x) {
    v[0] = x.x;
    v[1] = x.y;
    v[2] = x.z;
    v[3] = x.w;
}
inline float4 rotation(float3 a, float3 b) {
    return float4(a * b, a.x * b.z + a.z * b.x);
}
inline float ftz(float x) {
    return NATIVE_FTZ ? x : (abs(x) < 0x1p-126f ? 0.f : x);
}
inline float2 ftz(float2 x) {
    return NATIVE_FTZ ? x : select(x, float2(0.f), abs(x) < 0x1p-126f);
}
inline float4 ftz(float4 x) {
    return NATIVE_FTZ ? x : select(x, float4(0.f), abs(x) < 0x1p-126f);
}

// Source rotations and SH sums for corners where a sign controls log interpolation.
inline float scalar_dot3(float3 a, float3 b) {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}
inline float3 reference_row(float3 b, float dl, float3 d, float3 q0, float3 q1, float3 q2) {
    float3 frame(scalar_dot3(b, q0), scalar_dot3(b, q1), scalar_dot3(b, q2));
    float3 ray(scalar_dot3(d, q0), scalar_dot3(d, q1), scalar_dot3(d, q2));
    return frame - dl * ray;
}
template <int lmax, int nw, typename S, typename Y> inline float reference_sh(S src, Y y, float h, float cp) {
    float cm0 = 1.f, cm1 = cp;
    float part[32] = {};
    for (int m = 0; m <= lmax; ++m) {
        float accum = 0.f;
        for (int l = m; l <= lmax; ++l) {
            int k = l * (l + 1) / 2 + m;
            auto t = y + 4 * k;
            float b = fma(h, fma(h, fma(h, t[3], t[2]), t[1]), t[0]);
            accum += b * src[k * nw];
        }
        float v = accum * (m ? cm1 : 1.f);
        if (m == 32)
            part[0] += v;
        else
            part[m] = v;
        if (m) {
            float next = (2.f * cp) * cm1 - cm0;
            cm0 = cm1;
            cm1 = next;
        }
    }
    for (int step = 16; step; step >>= 1)
        for (int j = 0; j < step; ++j)
            part[j] += part[j + step];
    return part[0];
}

inline float4 cubic_weights(float u) {
    float um = u - 1.f, up = u + 1.f, v = 2.f - u;
    return float4(u * um * v / 6.f, -up * um * v * 0.5f, up * u * v * 0.5f, up * u * um / 6.f);
}
inline float solar_coordinate(float h, float z) {
    float td = sqrt(max(0.f, h * (12742.f + h)));
    return sqrt(clamp((z + td) / ((6371.f + h) + td), 0.f, 1.f));
}
inline float2 azimuth(float2 xy, float rho) {
    if (rho <= 1e-12f)
        return float2(1.f, 0.f);
    bool major_x = abs(xy.x) >= abs(xy.y);
    float major = major_x ? xy.x : xy.y, minor = major_x ? xy.y : xy.x;
    float z = minor / major, z2 = z * z, rt = sqrt(1.f + z2);
    float2 v(copysign(1.f - z2 / (rt * (rt + 1.f)), major), copysign(abs(z) / rt, minor));
    return major_x ? v : v.yx;
}
inline float hg_phase(float u, float g, float g2, float num) {
    float den = max(1e-20f, (1.f + g2) - (2.f * g) * u);
    return num / (den * sqrt(den));
}
template <bool extended, typename P> inline float strato_density(float h, P phys) {
    if (extended && h > phys[9])
        return 0.f;
    float t = (h - phys[6]) * phys[7];
    return ftz(fast::exp(-0.5f * (t * t)) * phys[8]);
}
constant constexpr int STRATO_LUT_BINS = 16384;
template <typename P> inline float strato_mie_phase(float u, int w, P chi, int nw) {
    float p0 = 1.f, p1 = u;
    float v = p0 * chi[w] + p1 * chi[nw + w];
    for (int l = 2; l <= 32; ++l) {
        float pn = ((float(2 * l - 1) * u) * p1 - float(l - 1) * p0) / float(l);
        v += pn * chi[l * nw + w];
        p0 = p1;
        p1 = pn;
    }
    return v / 12.566370614359172f;
}
template <typename P> inline float strato_mie_lut(float u, int w, P lut, int nw) {
    float x = (clamp(u, -1.f, 1.f) + 1.f) * float(STRATO_LUT_BINS / 2);
    int i = min(int(x), STRATO_LUT_BINS - 1);
    float f = x - float(i);
    float a = lut[i * nw + w];
    float b = lut[(i + 1) * nw + w];
    return fma(f, b - a, a);
}
constant constexpr int HG_BINS = 32;
constant constexpr int HG_NODES = HG_BINS + 5;
inline void hg_stencil(float angle, thread int &knot, thread float w[6]) {
    knot = clamp(int(angle), 0, HG_BINS - 1);
    float t = clamp(angle - float(knot), 0.f, 1.f);
    const float inv[6] = {-1.f / 120.f, 1.f / 24.f, -1.f / 12.f, 1.f / 12.f, -1.f / 24.f, 1.f / 120.f};
    for (int j = 0; j < 6; ++j) {
        float acc = inv[j];
        for (int k = 0; k < 6; ++k)
            if (k != j)
                acc *= t + float(2 - k);
        w[j] = acc;
    }
}

template <typename R, typename H, typename C>
inline void node_frame(device float *pt, device int *c0cp_out, float h, float t, float3 origin, R ray, H hg,
                       int nh, C cg, int nc, int c0_flags) {
    float3 d = load3(ray + 3);
    float3 q = fma(float3(t), d, origin);
    float rho = length(q.xy);
    float2 axis = rho > 1e-12f ? q.xy / rho : float2(1.f, 0.f);
    float angle = fast::atan2(rho, q.z);
    int i = bracket(hg, nh, h), j = bracket(cg, nc, angle);
    float ah = clamp((h - hg[i]) / (hg[i + 1] - hg[i]), 0.f, 1.f);
    float ac = clamp((angle - cg[j]) / (cg[j + 1] - cg[j]), 0.f, 1.f);
    // Inside the grid the interpolated angle reconstructs atan2(rho,q.z).
    // Recover its sine and cosine directly from the normalized position.
    float inv_r = rsqrt(dot(q, q));
    float cs = q.z * inv_r, sn = rho * inv_r;
    if (angle < cg[0] || angle > cg[nc - 1])
        sn = sincos(clamp(angle, cg[0], cg[nc - 1]), cs);
    float cp = ray[9] > 1e-12f ? clamp(dot(d.xy, axis) / ray[9], -1.f, 1.f) : 1.f;
    pt[1] = ah;
    pt[2] = ac;
    pt[8] = axis.x;
    pt[9] = axis.y;
    pt[10] = cs;
    pt[11] = sn;
    c0cp_out[0] = (i * nc + j) | c0_flags;
    c0cp_out[1] = as_type<int>(cp);
}
