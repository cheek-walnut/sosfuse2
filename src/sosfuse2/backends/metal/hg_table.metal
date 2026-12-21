// Tabulate the mirrored ground quadrature on an angular grid for smooth HG scattering.

uint tx = thread_position_in_grid.x;
int lane = int(tx & 15u);
int pi = int(tx >> 4);
int ti = int(thread_position_in_grid.y);
int c_idx = int(thread_position_in_grid.z);
if (pi >= HG_NODES)
    return;
int base_lane = int(thread_index_in_simdgroup & 16u);

float step = 3.14159265358979323846f / float(HG_BINS);
float ta = float(ti - 2) * step;
float pa = float(pi - 2) * step;
float st = precise::sin(ta), ct = precise::cos(ta);
float sp = precise::sin(pa), cp = precise::cos(pa);
float ex = st * cp, ey = abs(st * sp);

float g = phys[5], g2 = g * g;
float hg_num = (1.f - g2) * 0.07957747154594767f;

int cell = owners[c_idx];
int j_start = goff[cell], j_end = goff[cell + 1];

float sum[WG];
for (int wg = 0; wg < WG; ++wg)
    sum[wg] = 0.f;

for (int j0 = j_start; j0 < j_end; j0 += 16) {
    int j = j0 + lane;
    float ph = 0.f;
    if (j < j_end) {
        auto gd = gdir + 3 * j;
        float d_dot = ct * gd[2] + ex * gd[0];
        float e_dot = ey * gd[1];
        ph = 0.5f * (hg_phase(clamp(d_dot + e_dot, -1.f, 1.f), g, g2, hg_num) +
                     hg_phase(clamp(d_dot - e_dot, -1.f, 1.f), g, g2, hg_num));
    }
    int cnt = min(16, j_end - j0);
    for (int k = 0; k < cnt; ++k) {
        float pk = simd_shuffle(ph, ushort(base_lane + k));
        for (int wg = 0; wg < WG; ++wg) {
            int w = wg * 16 + lane;
            if (w < W)
                sum[wg] = fma(pk, gval[(j0 + k) * W + w], sum[wg]);
        }
    }
}
size_t out_off = ((size_t(c_idx) * HG_NODES + ti) * HG_NODES + pi) * W;
for (int wg = 0; wg < WG; ++wg) {
    int w = wg * 16 + lane;
    if (w < W)
        table[out_off + w] = sum[wg];
}
