// Run one block at a time on a team of host threads. All threads must reach
// each block barrier. Warp collectives are independent between warps.
#ifndef SOSFUSE2_TEST_CUDA_BLOCK_H
#define SOSFUSE2_TEST_CUDA_BLOCK_H

#include "cuda_warp.h"

Dim blockDim{};
static thread_local Dim host_thread, host_block;
static WarpBarrier block_barrier;
#define threadIdx host_thread
#define blockIdx host_block
#define __syncthreads() block_barrier.wait(blockDim.x)
#undef __shared__
#define __shared__ static

static bool block_or(bool predicate) {
    static bool votes[max_host_warps * 32];
    votes[threadIdx.x] = predicate;
    __syncthreads();
    bool result = false;
    for (int tid = 0; tid < blockDim.x; ++tid)
        result |= votes[tid];
    __syncthreads();
    return result;
}
#define __syncthreads_or(p) block_or(p)

template <class Work> static void blocks(int threads, int columns, int rows, Work work) {
    if (threads <= 0 || threads > max_host_warps * 32 || threads % 32 != 0)
        std::abort();
    blockDim = {threads, 1, 1};
    std::vector<std::thread> team;
    for (int tid = 0; tid < threads; ++tid) {
        team.emplace_back([=] {
            threadIdx.x = tid;
            host_lane = tid % 32;
            host_warp = tid / 32;
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < columns; ++x) {
                    blockIdx = {x, y, 0};
                    work();
                    __syncthreads(); // All lanes finish before shared memory is reused.
                }
            }
        });
    }
    for (auto &thread : team)
        thread.join();
}

#endif // SOSFUSE2_TEST_CUDA_BLOCK_H
