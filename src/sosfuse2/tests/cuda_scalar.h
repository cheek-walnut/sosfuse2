// Single-lane checks can call scalar helpers and supply all lanes explicitly
// in a loop. Use cuda_warp.h for stages that exchange or vote on lane values.
#ifndef SOSFUSE2_TEST_CUDA_SCALAR_H
#define SOSFUSE2_TEST_CUDA_SCALAR_H

#include <math.h>
#include "cuda_stub.h"

Dim blockIdx{}, threadIdx{}, blockDim{};
extern "C" {
float4 shared_vectors[25000];
}

#endif // SOSFUSE2_TEST_CUDA_SCALAR_H
