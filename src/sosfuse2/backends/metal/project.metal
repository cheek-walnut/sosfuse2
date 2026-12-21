// One threadgroup handles a group of four wavelengths in one cell. Stream the
// basis and share eight rays at a time for compensated accumulation.
// Mode 0 writes moments, mode 1 adds flux and mode 2 writes only flux.

uint lid = thread_position_in_threadgroup.x;
int w0 = int(threadgroup_position_in_grid.x) * 4;
int c = int(threadgroup_position_in_grid.y);
int nr = cells[cells_shape[0] - 1];
int r0 = cells[c], r1 = cells[c + 1];
int mode = proj_mode[0];

if (mode == 2) {
    if (lid != 0)
        return;
    float4 sum(0.f), correction(0.f);
    for (int start = r0; start < r1; start += 8) {
        int end = min(start + 8, r1);
        float4 block(0.f);
        for (int r = start; r < end; ++r) {
            float dz = max(0.f, compact[9 * r + 5]);
            if (dz > 0.f) {
                auto base_w = weighted + (4 * nr + r) * W + w0;
                block += float4(w0 < W ? base_w[0] : 0.f, w0 + 1 < W ? base_w[1] : 0.f,
                                w0 + 2 < W ? base_w[2] : 0.f, w0 + 3 < W ? base_w[3] : 0.f) *
                         dz;
            }
        }
        float4 y = block - correction;
        float4 next = sum + y;
        correction = (next - sum) - y;
        sum = next;
    }
    auto out = moment + c * W + w0;
    if (w0 < W)
        out[0] = sum.x;
    if (w0 + 1 < W)
        out[1] = sum.y;
    if (w0 + 2 < W)
        out[2] = sum.z;
    if (w0 + 3 < W)
        out[3] = sum.w;
    return;
}

int total_k = mode == 1 ? (5 + K) : (4 + K);
threadgroup float4 tw[64];
for (int k_base = 0; k_base < total_k; k_base += TG) {
    int k = k_base + int(lid);
    bool active = k < total_k;
    int sh = k - 4;
    int m = 0;
    if (active && !PREMUL && sh >= 0 && sh < K) {
        int l = int((sqrt(float(8 * sh + 1)) - 1.f) * 0.5f);
        m = sh - l * (l + 1) / 2;
    }
    float4 sum(0.f), correction(0.f);
    for (int chunk = r0; chunk < r1; chunk += 64) {
        int chunk_end = min(chunk + 64, r1);
        int chunk_len = chunk_end - chunk;
        for (int j = int(lid); j < chunk_len; j += TG) {
            auto base_w = weighted + (4 * nr + chunk + j) * W + w0;
            tw[j] = float4(w0 < W ? base_w[0] : 0.f, w0 + 1 < W ? base_w[1] : 0.f,
                           w0 + 2 < W ? base_w[2] : 0.f, w0 + 3 < W ? base_w[3] : 0.f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (int start = chunk; start < chunk_end; start += 8) {
                int end = min(start + 8, chunk_end);
                float4 block(0.f);
                if (k < 4) {
                    auto v = weighted + k * nr * W + w0;
                    for (int r = start; r < end; ++r) {
                        auto row = v + r * W;
                        block += float4(w0 < W ? row[0] : 0.f, w0 + 1 < W ? row[1] : 0.f,
                                        w0 + 2 < W ? row[2] : 0.f, w0 + 3 < W ? row[3] : 0.f);
                    }
                } else if (k == 4 + K) {
                    for (int r = start; r < end; ++r) {
                        float dz = max(0.f, compact[9 * r + 5]);
                        if (dz > 0.f)
                            block += tw[r - chunk] * dz;
                    }
                } else {
                    for (int r = start; r < end; ++r) {
                        float fac =
                            PREMUL ? basis[r * K + sh] : (basis[r * K + sh] * cosine[r * (L + 1) + m]);
                        block += tw[r - chunk] * fac;
                    }
                }
                float4 y = block - correction;
                float4 next = sum + y;
                correction = (next - sum) - y;
                sum = next;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        auto out = moment + (c * total_k + k) * W + w0;
        if (w0 < W)
            out[0] = sum.x;
        if (w0 + 1 < W)
            out[1] = sum.y;
        if (w0 + 2 < W)
            out[2] = sum.z;
        if (w0 + 3 < W)
            out[3] = sum.w;
    }
}
