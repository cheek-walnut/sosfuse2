#include "cuda_scalar.h"
#include "kernel.cu"

extern "C" float phase_c(float mu, int w, const float *chi) {
    return mie_phase(mu, w, chi);
}

extern "C" int phase_bins() {
    return STRATO_LUT_BINS;
}
extern "C" int sample_size() {
    return sizeof(Sample);
}

extern "C" void build_phase_lut(float *chi) {
    blockDim.x = 1;
    for (blockIdx.x = 0; blockIdx.x < (STRATO_LUT_BINS + 1) * FW; ++blockIdx.x)
        strato_lut_build(chi);
}
