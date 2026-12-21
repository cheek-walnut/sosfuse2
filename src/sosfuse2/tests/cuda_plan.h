// Standalone visitor plan kernels. Each driver defines its own block
// barriers and provides visitor_plan.cu from the checkout being tested.
#ifndef SOSFUSE2_TEST_CUDA_PLAN_H
#define SOSFUSE2_TEST_CUDA_PLAN_H

extern "C" {
int cnt[128], run[128];
}
#define __float_as_uint(x) ((unsigned)__float_as_int(x))
#define atomicAdd(p, value) __atomic_fetch_add(p, value, __ATOMIC_RELAXED)
#define atomicOr(p, value) __atomic_fetch_or(p, value, __ATOMIC_RELAXED)

static unsigned __match_any_sync(unsigned mask, int value) {
    static int values[max_host_warps][32];
    auto &keys = values[host_warp];
    keys[host_lane] = value;
    warp_sync(mask);
    unsigned peers = 0;
    for (int i = 0; i < 32; ++i)
        if ((mask & (1u << i)) && keys[i] == value)
            peers |= 1u << i;
    warp_sync(mask);
    return peers;
}

// Both arrays in this program use external dynamic shared storage.
#undef __shared__
#define __shared__
#include "visitor_plan.cu"
#undef __shared__
#define __shared__ static

#endif // SOSFUSE2_TEST_CUDA_PLAN_H
