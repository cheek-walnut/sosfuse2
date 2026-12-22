#pragma once

// Opt-in homogeneous air shells (atmosphere/profile_inputs.py::with_layers).
// Isolated in this header so ordinary continuous-atmosphere kernels never need to read it.
// Expands to nothing unless compiled for homogeneous-shell runs.

#ifdef LAYERED_AIR
// The host appends [count, count + 1 boundaries in km, air per shell, the part of each FP64
// boundary dropped by FP32] to sun_h[0..nsh) (density_profiles.py::layer_buffer). Air is constant
// inside each shell: RaySegments::visit divides every ray at shell boundaries, profile_at returns
// the piece's air, and first order evaluates the solar column in closed form.
struct AirLayers {
    const float *edge, *air, *fine;
    int count;
    const float *absorption;
    // Boundary j minus boundary i using the FP64 low parts so thin shells keep exact thickness.
    __device__ __forceinline__ float between(int i, int j) const {
        return (edge[j] - edge[i]) + (fine[j] - fine[i]);
    }
};

__device__ __forceinline__ AirLayers air_layers(const float *tail) {
    const int n = (int)fabsf(tail[0]);
    return {tail + 1, tail + n + 2, tail + 2 * n + 2, n,
            tail[0] < 0.f ? tail + 3 * n + 3 : nullptr};
}

// z * z + (e - h) * (12742 + e + h) for boundary e + fine: squared half chord of the solar ray
// through (h, z) inside the boundary ball, keeping first-order rounding terms when grazing.
__device__ __forceinline__ float grazing_square(float e, float fine, float h, float z) {
    const float a = e - h, t = a - e;
    const float a_low = ((e - (a - t)) - (h + t)) + fine;
    const float s = 12742.f + e, b = s + h;
    const float b_low = ((e - (s - 12742.f)) + (h - (b - s))) + fine;
    const float square = z * z;
    return fmaf(a, b, square) + (fmaf(z, z, -square) + (a * b_low + a_low * b));
}

// Closed-form air column from height h toward the Sun (z along solar axis).
// Matches backends/numpy_reference.py::layer_sun_column in FP32 order.
__device__ float layer_sun_column(float h, float z, const AirLayers &layers) {
    float column = 0.f;
    float d_lo = ((layers.edge[0] - h) + layers.fine[0]) * ((12742.f + layers.edge[0]) + h);
    float g_lo = grazing_square(layers.edge[0], layers.fine[0], h, z);
    g_lo = g_lo > 0.f ? sqrtf(g_lo) : 0.f;
    for (int i = 0; i < layers.count; ++i) {
        const float lo = layers.edge[i], hi = layers.edge[i + 1];
        const float d_hi = ((hi - h) + layers.fine[i + 1]) * ((12742.f + hi) + h);
        float g_hi = grazing_square(hi, layers.fine[i + 1], h, z);
        g_hi = g_hi > 0.f ? sqrtf(g_hi) : 0.f;
        if (g_hi > 0.f) {
            const float full =
                g_lo > 0.f ? layers.between(i, i + 1) * ((12742.f + hi) + lo) / (g_hi + g_lo)
                           : g_hi;
            float length;
            if (d_hi <= 0.f)  // above the shell: crossed twice by a descending ray
                length = z < 0.f ? 2.f * full : 0.f;
            else if (d_lo > 0.f)  // below the shell
                length = full;
            else if (z >= 0.f)  // inside, leaving upward
                length = d_hi / (g_hi + z);
            else  // inside, first descending
                length = g_lo > 0.f ? full - d_lo / (g_lo - z) : g_hi - z;
            column += layers.air[i] * length;
        }
        d_lo = d_hi;
        g_lo = g_hi;
    }
    return column;
}

// Walk one ray shell by shell from its start to top or ground, driven by FP64 host seeds
// (solve/ray_bundle.py::layer_paths). With solar=true, also splits at night-side solar grazing.
struct LayerWalk {
    AirLayers layers;
    float pd, h0, r0, px, py, z0, dx, dy, dz, gap;
    float t = 0.f, rem;
    int above, k, lane;
    bool out, solar, done = false;

    __device__ LayerWalk(const AirLayers &shells, const float *p, const float *d, float pd_,
                         float gap_, float code, float first_, bool solar_, int lane_)
        : layers(shells), pd(pd_), h0(p[3]), r0(p[4]), px(p[0]), py(p[1]), z0(p[2]), dx(d[0]),
          dy(d[1]), dz(d[2]), gap(gap_), rem(first_), above((int)code & 255), k((int)code >> 8),
          lane(lane_), out(pd_ >= 0.f), solar(solar_) {}

    __device__ float half_chord(int j) const {
        const float w = layers.between(above, j) + gap;
        return sqrtf(w * ((12742.f + 2.f * layers.edge[j]) - w));
    }

    __device__ float whole(int shell) const {
        const float lo = layers.edge[shell], hi = layers.edge[shell + 1];
        return layers.between(shell, shell + 1) * ((12742.f + hi) + lo) /
               (half_chord(shell + 1) + half_chord(shell));
    }

    __device__ void advance() {
        if (out) {
            if (++k >= layers.count)
                done = true;
            else
                rem = whole(k);
        } else if (k >= above) {
            if (--k < 0)
                done = true;
            else
                rem = k >= above ? whole(k) : half_chord(above);
        } else {
            out = true;
            rem = half_chord(above);
        }
    }

    __device__ float solar_cut(float from, float to) const {
        float cut = to;
        if (lane == 0) {
            const float a = dx * dx + dy * dy, b = px * dx + py * dy, tol = 1e-4f * (to - from);
            for (int i = 0; i <= layers.count; ++i) {
                const float e = layers.edge[i];
                const float c = (h0 - e) * ((6371.f + e) + r0) - z0 * z0;
                const float disc = b * b - a * c;
                if (disc <= 0.f)
                    continue;
                const float q = b < 0.f ? sqrtf(disc) - b : -(b + sqrtf(disc));
#pragma unroll
                for (int root = 0; root < 2; ++root) {
                    if (root ? !(a > 1e-20f) : q == 0.f)
                        continue;
                    const float x = root ? q / a : c / q;
                    if (x > from + tol && x < cut - tol && z0 + x * dz < 0.f)
                        cut = x;
                }
            }
        }
        return __shfl_sync(0xffffffffu, cut, 0);
    }

    __device__ bool next(float stop, bool last, float &from, float &length, int &shell,
                         bool &outward) {
        while (!done) {
            if (!(rem > 1e-8f)) {
                advance();
                continue;
            }
            const float snap = fminf(1e-4f * rem, 2e-6f * fmaxf(1.f, t + rem));
            float size = rem;
            bool whole_piece = true;
            if (!last && t + rem > stop + snap) {
                size = stop - t;
                whole_piece = false;
                if (size <= snap)
                    return false;
            }
            if (solar) {
                const float cut = solar_cut(t, t + size);
                if (cut < t + size) {
                    size = cut - t;
                    whole_piece = false;
                }
            }
            from = t;
            length = size;
            shell = k;
            outward = out;
            t += size;
            if (whole_piece)
                advance();
            else
                rem -= size;
            return true;
        }
        return false;
    }
};
#endif // LAYERED_AIR
