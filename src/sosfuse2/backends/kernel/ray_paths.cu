// ---- Ray and segment traversal ----
// The offset tables use absolute ray and edge numbers, including in chunked launches.
// Each stored segment owns a contiguous range of point records. Layered air can
// subdivide a segment without creating new records. See numpy_reference.py::split_layers.

#ifndef LUT_ONLY

// Return the last start at or before ray. Equal starts skip empty cells.
// Callers have checked offsets[0] <= ray < offsets[cells].
__device__ __forceinline__ int cell_for_ray(const int64_t *offsets, int cells, int64_t ray) {
    int lo = 0, hi = cells - 1;
    while (lo < hi) {
        const int mid = lo + ((hi - lo + 1) >> 1);
        if (offsets[mid] <= ray)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ int warp_cell_for_ray(const int64_t *offsets, int cells, int64_t ray, int lane) {
    const int cell = lane == 0 ? cell_for_ray(offsets, cells, ray) : 0;
    return __shfl_sync(0xffffffffu, cell, 0);
}

struct RaySegments {
    const float *p, *d;
    const RayGeometry &geometry;
    const PathEdge *edges;
    uint32_t begin, end;
    const uint16_t *lower;

    // All lanes visit the same pieces in distance order. A shell walk persists
    // across stored edges. Its final piece ends at the physical ground or top
    // even when the last few entries in the edge table have zero length.
    template <class Profile, class Integrate>
    __device__ __forceinline__ void visit(Profile &profile, bool first, int lane, Integrate integrate) const {
#ifdef LAYERED_AIR
        LayerWalk walk(air_layers(profile.aer2), p, d, geometry.pd, geometry.tangent_gap,
                       geometry.shells, geometry.first_piece, first, lane);
        uint32_t limit = end;
        while (limit > begin + 1 && fabsf(edges[limit - 2].signed_length) <= 1e-8f)
            --limit;
#else
        const uint32_t limit = end;
#endif
        for (uint32_t seg = begin; seg + 1 < limit; ++seg) {
            if (fabsf(edges[seg].signed_length) <= 1e-8f)
                continue;
#ifdef LAYERED_AIR
            float from, length;
            int shell;
            bool low;
            while (walk.next(edges[seg + 1].t, seg + 2 == limit, from, length, shell, low)) {
                profile.layer_air = walk.layers.air[shell];
                profile.layer_absorption = walk.layers.absorption ? walk.layers.absorption[shell] : -1.f;
                const PathSegment piece = {low ? from : from + length, length, p[3], p[4],
                                           geometry, low, edges[seg].signed_length < 0.f};
                integrate(seg, piece);
            }
#else
            const bool low = (*lower >> (seg - begin)) & 1;
            integrate(seg, path_segment(p, geometry, edges + seg, low));
#endif
        }
    }
};

#endif // !LUT_ONLY
