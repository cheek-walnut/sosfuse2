// Contract the source in ascending degree order for the general visitor layout.

constexpr int K = (L + 1) * (L + 2) / 2;
constexpr int NW = 128 / WCHUNK;
threadgroup float plane[K * WCHUNK];

uint lid = thread_position_in_threadgroup.x;
uint tgid = threadgroup_position_in_grid.x;
if (int(tgid) >= bstart[NLCELL])
    return;

int c = blk[3 * int(tgid)];
int s0 = blk[3 * int(tgid) + 1];
int s1 = blk[3 * int(tgid) + 2];
if (s0 >= s1)
    return;

float ha_c = densities[2 * (c / NC) + 1];
int worker = int(lid) / WCHUNK;
int lw = int(lid) % WCHUNK;
int total = s1 - s0;
int p0 = s0 + (total * worker) / NW;
int p1 = s0 + (total * (worker + 1)) / NW;

auto cell_sh = src_sh + size_t(c) * K * W;
for (int w0 = 0; w0 < W; w0 += WCHUNK) {
    int w = w0 + lw;
    for (int idx = int(lid); idx < K * WCHUNK; idx += 128) {
        int k = idx / WCHUNK;
        int wl = idx % WCHUNK;
        int gw = w0 + wl;
        plane[idx] = gw < W ? cell_sh[k * W + gw] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float modes[L + 1];
    int prev_ray = -1;
    auto in_rcp = (device const uint2 *)sorted_rcp;
    for (int idx = p0; idx < p1; ++idx) {
        uint2 rcp = in_rcp[idx];
        int r = int(rcp.x);
        if (r != prev_ray) {
            auto yb = basis + r * K;
#pragma unroll
            for (int m = 0; m <= L; ++m) {
                float acc = 0.f;
                int k = (m * (m + 1)) / 2 + m;
                for (int l = m; l <= L; ++l) {
                    if (l > m)
                        k += l;
                    acc = fma(yb[k], plane[k * WCHUNK + lw], acc);
                }
                modes[m] = acc;
            }
            prev_ray = r;
        }
        if (w < WP) {
            if (w < W) {
                float cp = as_type<float>(rcp.y);
                float val = modes[0];
                float prev = 1.f, cm = cp;
#pragma unroll
                for (int m = 1; m <= L; ++m) {
                    val = fma(cm, modes[m], val);
                    float next = 2.f * cp * cm - prev;
                    prev = cm;
                    cm = next;
                }
                aero[size_t(idx) * WP + w] = ftz(val * ha_c);
            } else {
                aero[size_t(idx) * WP + w] = 0.f;
            }
        }
    }
    if (w0 + WCHUNK < W)
        threadgroup_barrier(mem_flags::mem_threadgroup);
}
