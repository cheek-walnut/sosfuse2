// A CPU warp for numerical tests. All participating threads must reach the
// same collective and name only lanes that participate in that collective.
#ifndef SOSFUSE2_TEST_CUDA_WARP_H
#define SOSFUSE2_TEST_CUDA_WARP_H

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

template <class T> static std::vector<T> read_vector(size_t n) {
    std::vector<T> data(n);
    if (std::fread(data.data(), sizeof(T), n, stdin) != n)
        std::abort();
    return data;
}

class WarpBarrier {
    std::mutex mutex;
    std::condition_variable changed;
    unsigned arrived = 0, generation = 0;

  public:
    void wait(unsigned lanes) {
        std::unique_lock<std::mutex> lock(mutex);
        const unsigned before = generation;
        if (++arrived == lanes) {
            arrived = 0;
            ++generation;
            changed.notify_all();
        } else {
            changed.wait(lock, [&] { return generation != before; });
        }
    }
};
// Multiple warps can execute different instructions at the same time. Keep
// both data and synchronization per warp, including the two half-warps.
struct HostWarp {
    WarpBarrier full, halves[2];
    bool votes[32];
};
static constexpr int max_host_warps = 32;
static HostWarp host_warps[max_host_warps];
static thread_local int host_lane, host_warp;
static void warp_sync(unsigned mask = 0xffffffffu) {
    auto &warp = host_warps[host_warp];
    // HG broadcasts use half-warps. Refracted FW15 rays leave one lane idle in each.
    if (mask == 0xffffffffu)
        warp.full.wait(32);
    else if (mask == (0xffffu << (host_lane & 16)))
        warp.halves[host_lane >> 4].wait(16);
    else if (mask == (0x7fffu << (host_lane & 16)) && (mask & (1u << host_lane)))
        warp.halves[host_lane >> 4].wait(15);
    else {
        std::fprintf(stderr, "unsupported warp mask %#x for lane %d\n", mask, host_lane);
        std::abort();
    }
}
template <class T> static T warp_read(T value, int source_lane, unsigned mask = 0xffffffffu) {
    static T exchange[max_host_warps][32];
    auto &values = exchange[host_warp];
    if (!(mask & (1u << (source_lane & 31)))) {
        std::fprintf(stderr, "shuffle reads lane %d outside mask %#x\n", source_lane, mask);
        std::abort();
    }
    values[host_lane] = value;
    warp_sync(mask);
    const T result = values[source_lane & 31];
    warp_sync(mask);
    return result;
}
template <class Work> static void run_warp(Work work) {
    std::vector<std::thread> lanes;
    for (int lane = 0; lane < 32; ++lane)
        lanes.emplace_back([=] {
            host_lane = lane;
            work();
        });
    for (auto &lane : lanes)
        lane.join();
}
// Use the kernel's integer typedefs without colliding with system headers.
#define int64_t ground_int64_t
#define uint64_t ground_uint64_t
#define SOSFUSE2_TEST_WARP
#include "cuda_stub.h"

static unsigned warp_ballot(unsigned mask, bool value) {
    auto &votes = host_warps[host_warp].votes;
    votes[host_lane] = value;
    warp_sync(mask);
    unsigned result = 0;
    for (int i = 0; i < 32; ++i)
        if ((mask & (1u << i)) && votes[i])
            result |= 1u << i;
    warp_sync(mask);
    return result;
}

inline unsigned __ballot_sync(unsigned mask, bool value) {
    return warp_ballot(mask, value);
}
inline void __syncwarp(unsigned mask = 0xffffffffu) {
    warp_sync(mask);
}

template <class T> inline T __shfl_sync(unsigned mask, T value, int source_lane) {
    return warp_read(value, source_lane, mask);
}
template <class T> inline T __shfl_up_sync(unsigned mask, T value, int delta) {
    return warp_read(value, host_lane >= delta ? host_lane - delta : host_lane, mask);
}
template <class T> inline T __shfl_down_sync(unsigned mask, T value, int delta) {
    return warp_read(value, host_lane + delta < 32 ? host_lane + delta : host_lane, mask);
}
template <class T> inline T __shfl_xor_sync(unsigned mask, T value, int delta) {
    return warp_read(value, host_lane ^ delta, mask);
}

static void host_sincos(float x, float *s, float *c) {
    *s = std::sin(x);
    *c = std::cos(x);
}
#define sincosf host_sincos

#endif // SOSFUSE2_TEST_CUDA_WARP_H
