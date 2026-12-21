// ---- Profile evaluation and optical-depth integration ----
// Read profiles.cu for altitude support and density interpolation.
// PathEdge bounds a stored segment. Shell crossings can divide it into smaller integration pieces.
// Compare path_point, split_layers and extinction_profile in numpy_reference.py.

#ifndef LUT_ONLY

struct ProfileParams {
    float height;
    const float *aer2;
    const float *table;
    int mask;
    float air_surface;
    float st_center = 0.f, st_sigma = 1.f, st_norm = 1.f;
#ifdef LAYERED_AIR
    float layer_air = 0.f, layer_absorption = -1.f;
#endif
};
struct ExtinctionParams {
    ProfileParams profile;
    const float *ext;
    const float *st_ext = nullptr;
};
#ifdef LAYERED_AIR
// Homogeneous air shells (atmosphere/density.py with_layers, opt-in by state; without -DLAYERED_AIR
// nothing here exists). The host appends [count, count + 1 boundaries in km, air per shell, the part
// of each FP64 boundary that its FP32 value drops] to sun_h[0..nsh) in the same device allocation
// (source_solver.Kernel.constants_device, density.layer_buffer), as the two-layer aerosol does, so
// the launch arguments do not change. Air is constant inside a shell: integrate_segments divides
// every ray at the shell boundaries, profile_at returns the air of the current piece, and first
// order takes the solar column in closed form.
// backends/sh_layout.py FastTransport.select chooses the roles.
struct AirLayers {
    const float *edge, *air, *fine;
    int count;
    const float *absorption;
    // Boundary j minus boundary i, of the FP64 boundaries: the thickness of a shell does not depend
    // on how its two boundaries round to FP32.
    __device__ __forceinline__ float between(int i, int j) const {
        return (edge[j] - edge[i]) + (fine[j] - fine[i]);
    }
};
__device__ __forceinline__ AirLayers air_layers(const float *tail) {
    const int n = (int)fabsf(tail[0]);
    return {tail + 1, tail + n + 2, tail + 2 * n + 2, n, tail[0] < 0.f ? tail + 3 * n + 3 : nullptr};
}
// z * z + (e - h) * (12742 + e + h) for the boundary e + fine: the squared half chord of the solar
// ray through a point at height h, z along the solar axis, inside the ball of the boundary. The
// terms cancel when the ray grazes the ball, so nothing is rounded before the sum: both products
// are exact inside the fused operations, and the rounding errors of the difference e - h and of the
// sum 12742 + e + h, which the error-free additions below give exactly, enter to first order
// together with the dropped part of the boundary (a chord of 0.25 km came out as zero when only the
// sum was rounded).
__device__ __forceinline__ float grazing_square(float e, float fine, float h, float z) {
    const float a = e - h, t = a - e;
    const float a_low = ((e - (a - t)) - (h + t)) + fine;
    const float s = 12742.f + e, b = s + h;
    const float b_low = ((e - (s - 12742.f)) + (h - (b - s))) + fine;
    const float square = z * z;
    return fmaf(a, b, square) + (fmaf(z, z, -square) + (a * b_low + a_low * b));
}
// Air column from height h toward the Sun, z the coordinate along the solar axis: the length of the
// solar ray inside each shell times the air of the shell (numpy_reference.py layer_sun_column, same
// FP32 order). g is the half chord of the solar ray inside the ball of a boundary; the length in a
// shell is a difference of two half chords, taken as a quotient so that a thin shell between two
// large balls keeps its relative accuracy.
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
            if (d_hi <= 0.f)  // the point is above the shell: crossed twice by a descending ray
                length = z < 0.f ? 2.f * full : 0.f;
            else if (d_lo > 0.f)  // the point is below the shell
                length = full;
            else if (z >= 0.f)  // inside, the ray leaves upward
                length = d_hi / (g_hi + z);
            else  // inside, the ray first descends
                length = g_lo > 0.f ? full - d_lo / (g_lo - z) : g_hi - z;
            column += layers.air[i] * length;
        }
        d_lo = d_hi;
        g_lo = g_hi;
    }
    return column;
}
// Pieces of one ray that each lie in one shell, from the start to the top or the ground. The host
// gives per ray, from FP64, the start shell, the first boundary above the tangent height of the
// line with its distance `gap` above that height, and the length of the first piece
// (ray_geometry.layer_paths): FP32 cannot place a tangent within millimetres of a boundary nor a
// start inside a shell thinner than the spacing of FP32 heights, so neither the order of the
// shells nor the first length depends on an FP32 discriminant or start height. A ray that the host
// ends on the ground has the ground as that boundary (above = 0), also when it only touches the
// ground, so the walk never passes its tangent point. With u the distance from the tangent point,
// boundary j lies at |u| = half_chord(j). The length of a whole shell is a difference of two half
// chords taken as a quotient, with the FP64 differences of the boundaries (AirLayers::between), so
// a shell of any thickness keeps its length wherever the ray starts; positions are sums of those
// lengths. A ray that starts on the ground horizontally or a rounding below it, and that the host
// does not end there, has the first boundary above the ground as the one above its tangent and
// passes the tangent point. A stored edge (shadow crossing, extra shell)
// only cuts a piece in two whose lengths add up to the shell's; an edge within a few FP32 steps of
// the end of a piece (and never more than 1e-4 of the piece) is that end, not a cut. No tolerance
// drops a piece or moves it to another shell. With solar = true (first order) a piece also ends
// where the solar ray through the path point grazes a boundary on the night side: the solar
// optical depth has a square-root kink there (numpy_reference.py split_layers).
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
    // Distance from the tangent point to boundary j, for j >= above.
    __device__ float half_chord(int j) const {
        const float w = layers.between(above, j) + gap;
        return sqrtf(w * ((12742.f + 2.f * layers.edge[j]) - w));
    }
    __device__ float whole(int shell) const {
        const float lo = layers.edge[shell], hi = layers.edge[shell + 1];
        return layers.between(shell, shell + 1) * ((12742.f + hi) + lo) /
               (half_chord(shell + 1) + half_chord(shell));
    }
    // Cross the boundary, or pass the tangent point, at the end of the current length.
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
    // First night-side grazing point of the solar ray strictly inside (from, to), or `to`. The
    // squared distance from the solar axis minus a squared boundary radius is a t^2 + 2 b t + c.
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
    // Next piece [from, from + length] of `shell`, ending at or before the stored edge `stop`;
    // false when the stored segment is used up. `last` marks the last stored segment of the ray:
    // the walk then ends at the top or the ground whatever the stored end.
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
#endif
// Geometry is in km. The origin row is [x, y, z, height, radius].
struct RayGeometry {
    float pd, shadow_begin, shadow_end;
#ifdef LAYERED_AIR
    // Host FP64 (launch_budget.LaunchBudgetMixin.layer_rays): the first boundary above the tangent height minus
    // that height, 256 * start shell + the index of that boundary, and the length of the first piece.
    float tangent_gap, shells, first_piece;
#endif
};
struct PathEdge {
    float t, signed_length;
};
struct PathSegment {
    float anchor, length, h0, r0;
    RayGeometry ray;
    bool lower, above;

    // Signed fraction from the lower end, increasing along the ray in both orientations.
    __device__ float start() const { return lower ? 0.f : -1.f; }
    __device__ float end() const { return lower ? 1.f : 0.f; }
    __device__ float node(float u) const {
        const float v = lower ? u : 1.f - u;
        return lower ? v * v : -(v * v);
    }
    __device__ float distance(float x) const { return fmaf(length, x, anchor); }
    __device__ float width(float a, float b) const { return length * (b - a); }
    __device__ float height(float x) const {
        const float t = distance(x);
        const float diff = t * (2.f * ray.pd + t);
        const float r = sqrtf(fmaf(r0, r0, diff));
        return support_height(clip(h0 + diff / (r + r0), 0.f, TOP_KM), above);
    }
    __device__ bool lit(float x) const {
        // Subtract the segment anchor first to resolve nodes very close to a shadow crossing.
        const float offset = length * x;
        return !(offset > ray.shadow_begin - anchor && offset < ray.shadow_end - anchor);
    }
};
__device__ __forceinline__ PathSegment path_segment(const float *p, RayGeometry ray,
                                                     const PathEdge *edge, bool lower) {
    return {edge[lower ? 0 : 1].t, fabsf(edge->signed_length), p[3], p[4], ray,
            lower, edge->signed_length < 0.f};
}
struct PathPoint {
    float x, h, rho, z, cx, sx;
};
__device__ __forceinline__ PathPoint path_point(const float *p, const float *d,
                                                const PathSegment &path, float u) {
    const float x = path.node(u), t = path.distance(x);
    const float qx = fmaf(t, d[0], p[0]), qy = fmaf(t, d[1], p[1]);
    const float rho = hypotf(qx, qy);
    return {x, path.height(x), rho, fmaf(t, d[2], p[2]),
            rho > 1e-12f ? qx / rho : 1.f, rho > 1e-12f ? qy / rho : 0.f};
}
// Direct SH records and their consumer must address the same four source corners.
struct PathCell {
    PathPoint point;
    float angle;
    int ir, j;
};
__device__ __forceinline__ PathCell locate_cell(const PathPoint &pt, const float *h, int nh,
                                              const float *chi, int nc) {
    const float angle = atan2f(pt.rho, pt.z);
    return {pt, angle, search(h, nh, pt.h), search(chi, nc, angle)};
}
__device__ __forceinline__ PathCell path_cell(const float *p, const float *d, const PathSegment &path,
                                            float u, const float *h, int nh, const float *chi, int nc) {
    return locate_cell(path_point(p, d, path, u), h, nh, chi, nc);
}
__device__ __forceinline__ float solar_coordinate(float h, float z) {
    const float tangent_distance = sqrtf(h * (12742.f + h));
    return sqrtf(clip((z + tangent_distance) / ((6371.f + h) + tangent_distance), 0.f, 1.f));
}
// Fixed separable components: air, tropospheric aerosol, O3, NO2, O4; stratosphere is separate.
__device__ __forceinline__ void profile_at(float h, const ProfileParams &profile, float *prof,
                                           float &st_prof) {
    const bool ext_lower = outside_support(h, false);
    const bool ext_air = outside_support(h, true);
    float x = profile_coordinate(h);
    int idx = min((int)x, PROFILE_LAST);
    float frac = x - (float)idx;
    if (ext_air) {
        prof[0] = 0.f;
#ifdef LAYERED_AIR
    } else if (true) {
        prof[0] = profile.layer_air;
        // Shell absorption has the same geometric support as air. Only extinction reads slot 2.
        if (profile.layer_absorption >= 0.f) {
            prof[1] = prof[3] = prof[4] = st_prof = 0.f;
            prof[2] = profile.layer_absorption;
            return;
        }
#endif
    } else if (profile.mask & 1) {
        float t0 = profile.table[idx * 3];
        prof[0] = t0 + frac * (profile.table[(idx + 1) * 3] - t0);
    } else {
        prof[0] = expf(-h / 8.f);
    }
    if (ext_lower) {
        prof[1] = 0.f;
        prof[2] = 0.f;
        prof[3] = 0.f;
        prof[4] = 0.f;
        st_prof = 0.f;
        return;
    }
    if constexpr (ProfilePolicy::two_layer)
        prof[1] = aerosol_two_layer(h, profile.aer2);
    else
        prof[1] = expf(-h / profile.height);
    if (profile.mask & 2) {
        float t1 = profile.table[idx * 3 + 1];
        prof[2] = t1 + frac * (profile.table[(idx + 1) * 3 + 1] - t1);
    } else {
        prof[2] = fmaxf(0.f, 1.f - fabsf(h - 25.f) / 15.f);
    }
    {
        float t2 = profile.table[idx * 3 + 2];
        prof[3] = t2 + frac * (profile.table[(idx + 1) * 3 + 2] - t2);
    }
    float q = prof[0] / profile.air_surface;
    prof[4] = q * q;
    if constexpr (ProfilePolicy::strato) {
        float st_t = (h - profile.st_center) / profile.st_sigma;
        st_prof = expf(-.5f * (st_t * st_t)) / profile.st_norm;
    } else {
        st_prof = 0.f;
    }
}
// Extinction of wavelength column gw from profile components (sum_k prof_k ext_k, then the
// stratospheric layer).
__device__ __forceinline__ float extinction_at(const float *prof, float st_prof,
                                               const ExtinctionParams &optics, int gw) {
    float b = 0.f;
#pragma unroll
    for (int k = 0; k < NCOMP; k++)
        b += prof[k] * optics.ext[k * FW + gw];
    if constexpr (ProfilePolicy::strato)
        b += st_prof * optics.st_ext[gw];
    return b;
}
__device__ __forceinline__ float beta_at(const PathSegment &path, float x,
                                         const ExtinctionParams &optics, int gw) {
    float pr[NCOMP], pst;
    profile_at(path.height(x), optics.profile, pr, pst);
    return extinction_at(pr, pst, optics, gw);
}
__device__ __forceinline__ float simpson_piece(const PathSegment &path, float x0, float x1,
                                              float b0, float b1, const ExtinctionParams &optics,
                                              int gw) {
    const float bm = beta_at(path, (x0 + x1) * .5f, optics, gw);
    return (path.width(x0, x1) / 6.f) * ((b0 + b1) + 4.f * bm);
}
#endif // !LUT_ONLY
