// Per-segment lower bound on optical depth across all wavelengths for pruning opaque segments.

int r = int(thread_position_in_grid.x);
int nr = ro_shape[0] - 1;
if (r >= nr)
    return;
constexpr int NSEG = STRATO ? 6 : 5;
float4 em03 = load4(ext_min);
float em4 = ext_min[4];
float em5 = STRATO ? ext_min[5] : 0.f;
int s0 = ro[r], s1 = ro[r + 1];
float prefix = 0.f;
for (int seg = s0; seg < s1; ++seg) {
    seg_depth[seg] = prefix;
    auto a = segment_sum + NSEG * seg;
    prefix += dot(em03, load4(a)) + em4 * a[4] + (STRATO ? em5 * a[5] : 0.f);
}
