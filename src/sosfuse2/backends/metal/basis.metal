// Reuse the associated Legendre basis for scattering and projection.

constexpr int K = (L + 1) * (L + 2) / 2;
int m = thread_position_in_grid.x, r = thread_position_in_grid.y;
auto ray = compact + 9 * r;
if (NEED_EXP && m == 0) {
    int left = 0, right = co_shape[0] - 1;
    while (left + 1 < right) {
        int mid = (left + right) / 2;
        if (co[mid] <= r)
            left = mid;
        else
            right = mid;
    }
    auto f = frames + 14 * left;
    auto out = expanded + 29 * r;
    for (int j = 0; j < 3; ++j) {
        out[j] = f[j];
        out[3 + j] = ray[j];
        out[6 + j] = ray[3 + j];
    }
    out[9] = ray[6];
    out[10] = ray[7];
    out[11] = f[12];
    out[21] = ray[8];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out[12 + 3 * i + j] = fma(-ray[3 + i], ray[j], f[3 + 3 * i + j]);
    if (bd_flag[0])
        for (int j = 0; j < 7; ++j)
            out[22 + j] = ends[7 * r + j];
}
float mu = ray[2], st = ray[6];
float cp = st > 1e-12f ? clamp(ray[0] / st, -1.f, 1.f) : 1.f;
float cm = 1.f, prev = cp;
if (m > 0) {
    cm = cp;
    prev = 1.f;
    for (int i = 2; i <= m; ++i) {
        float next = 2.f * cp * cm - prev;
        prev = cm;
        cm = next;
    }
}
if (!PREMUL)
    cosine[r * (L + 1) + m] = cm;
float z0 = 0.28209479177387814f;
for (int i = 1; i <= m; ++i)
    z0 = (z0 * norms[2 * K + i]) * st;
float factor = m ? 1.4142135623730951f : 1.f;
float z1 = 0.f;
for (int l = m; l <= L; ++l) {
    int k = l * (l + 1) / 2 + m;
    float z;
    if (l == m)
        z = z0;
    else if (l == m + 1) {
        z1 = (sqrt(float(2 * m + 3)) * mu) * z0;
        z = z1;
    } else {
        z = (norms[k] * mu) * z1 - norms[K + k] * z0;
        z0 = z1;
        z1 = z;
    }
    float yv = factor * z;
    basis[r * K + k] = PREMUL ? (yv * cm) : yv;
}
