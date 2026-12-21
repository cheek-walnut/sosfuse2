// Per-wavelength partial reductions consumed by _device_source_metrics.
// Each block covers 4096 rows. Check the new value for non-finites even
// when that wavelength has already converged and its old value is frozen.
extern "C" __global__ void source_metrics(const float *g, const float *x, long long rows,
                                          unsigned frozen, unsigned *partials) {
    __shared__ unsigned maxima[2][32];
    __shared__ unsigned invalid[32];
    const unsigned w = threadIdx.x;
    const unsigned waves = blockDim.x;
    if (threadIdx.y == 0) {
        maxima[0][w] = maxima[1][w] = invalid[w] = 0;
    }
    __syncthreads();
    unsigned bad = 0, magnitude = 0, difference = 0;
    const long long start = (long long)blockIdx.x * 4096;
    for (long long row = start + threadIdx.y; row < rows && row < start + 4096; row += blockDim.y) {
        const long long i = row * waves + w;
        const float current = g[i], old = x[i];
        bad += !isfinite(current);
        const float value = (frozen & (1u << w)) ? old : current;
        // Positive IEEE words have numeric order, with NaNs above infinity.
        magnitude = max(magnitude, __float_as_uint(fabsf(value)));
        difference = max(difference, __float_as_uint(fabsf(value - old)));
    }
    atomicAdd(&invalid[w], bad);
    atomicMax(&maxima[0][w], magnitude);
    atomicMax(&maxima[1][w], difference);
    __syncthreads();
    if (threadIdx.y == 0) {
        unsigned *out = partials + blockIdx.x * 3 * waves + w;
        out[0] = invalid[w];
        out[waves] = maxima[0][w];
        out[2 * waves] = maxima[1][w];
    }
}
