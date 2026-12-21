// The CUDA branch uses both warp shuffles and shared memory. The host
// branch of the same source is also tested ray by ray in layered_ray.cpp.
#include "cuda_launch.h"

#define __CUDACC__
#include "layered_rayleigh.cu"

extern "C" __attribute__((visibility("default"))) int execute(const char *name, int threads, int columns,
                                                              int rows, int count, void **args) {
    if (std::strcmp(name, "layered_transport") != 0)
        return 3;
    const Launch launch{threads, columns, rows, count, args};
    return launch(layered_transport);
}
