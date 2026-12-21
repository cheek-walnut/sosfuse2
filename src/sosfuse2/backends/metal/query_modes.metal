// Contract the SH coefficients for each unique ray and source cell.
// A single thread accumulates one order at one wavelength in increasing degree.

constexpr int K = (L + 1) * (L + 2) / 2;
constexpr int STRIDE = 10 + (STRATO ? 2 * K : K);
int w = thread_position_in_grid.x, m = thread_position_in_grid.y, pair = thread_position_in_grid.z;
if (w >= W || m > L)
    return;
int r = pairs[2 * pair], c = pairs[2 * pair + 1];
auto src = field + (size_t(c) * STRIDE + 10) * W + w;
float v = 0.f;
if (COMBINE) {
    int ir = c / NC;
    float hr_v = st_comb[3 * ir];
    float ha_c = st_comb[3 * ir + 1];
    float hs_c = st_comb[3 * ir + 2];
    if (SKIP_THIN) {
        float cut = 1e-7f * hr_v;
        ha_c = ha_c > cut ? ha_c : 0.f;
        hs_c = hs_c > cut ? hs_c : 0.f;
    }
    if (ha_c != 0.f || hs_c != 0.f) {
        int k = m * (m + 1) / 2 + m;
        for (int l = m; l <= L; ++l) {
            float cv =
                (ha_c != 0.f ? src[k * W] * ha_c : 0.f) + (hs_c != 0.f ? src[(K + k) * W] * hs_c : 0.f);
            v = ftz(v + ftz(basis[r * K + k] * ftz(cv)));
            k += l + 1;
        }
    }
} else {
    int k = m * (m + 1) / 2 + m;
    auto srcp = src + (PLANE * K) * W;
    for (int l = m; l <= L; ++l) {
        v = ftz(v + ftz(basis[r * K + k] * ftz(srcp[k * W])));
        k += l + 1;
    }
}
out[(size_t(pair) * (L + 1) + m) * W + w] = v;
