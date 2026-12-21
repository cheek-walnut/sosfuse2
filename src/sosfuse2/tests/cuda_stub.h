// CUDA types for clang++ checks of the production translation unit. The syntax
// path must also work with no system headers. cuda_warp.h supplies the real
// lane exchange and barriers when a driver runs a warp on CPU threads.
#ifndef SOSFUSE2_TEST_CUDA_STUB_H
#define SOSFUSE2_TEST_CUDA_STUB_H

#define __device__
#define __global__
#define __constant__
#define __shared__
#define __forceinline__ inline
#define __noinline__
#define __align__(n) alignas(n)
#define __launch_bounds__(...)

typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

struct Dim {
    int x, y, z;
};
extern Dim blockIdx, threadIdx, blockDim;

// CUDA C++ Programming Guide 12.9, table 8. A host float[2] alone would
// miss the eight-byte alignment required by vector loads and shared scratch.
struct alignas(8) int2 {
    int x, y;
};
struct alignas(8) float2 {
    float x, y;
};
struct alignas(16) int4 {
    int x, y, z, w;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
inline int2 make_int2(int x, int y) {
    return {x, y};
}
inline float4 make_float4(float x, float y, float z, float w) {
    return {x, y, z, w};
}

template <class T> inline T min(T a, T b) {
    return a < b ? a : b;
}
template <class T> inline T max(T a, T b) {
    return a > b ? a : b;
}
template <class T> inline T __ldcg(const T *p) {
    return *p;
}

inline int __float_as_int(float x) {
    int y;
    __builtin_memcpy(&y, &x, sizeof(y));
    return y;
}
inline float __int_as_float(int x) {
    float y;
    __builtin_memcpy(&y, &x, sizeof(y));
    return y;
}
inline int __popc(unsigned x) {
    return __builtin_popcount(x);
}
inline int __ffs(int x) {
    return __builtin_ffs(x);
}

// Drivers that exercise block communication provide their own operations.
inline void __syncthreads() {
}
inline int __syncthreads_or(int p) {
    return p;
}
inline void __threadfence() {
}
inline unsigned long long clock64() {
    return 0;
}
inline double atomicAdd(double *, double) {
    return 0;
}
inline float atomicAdd(float *, float) {
    return 0;
}
inline int atomicAdd(int *, int) {
    return 0;
}
inline unsigned atomicAdd(unsigned *, unsigned) {
    return 0;
}

#ifndef SOSFUSE2_TEST_WARP
unsigned atomicOr(unsigned *, unsigned);
inline void __syncwarp() {
}
inline unsigned __ballot_sync(unsigned, bool) {
    return 0;
}
template <class T> T __shfl_sync(unsigned, T v, int) {
    return v;
}
template <class T> T __shfl_down_sync(unsigned, T v, int) {
    return v;
}
template <class T> T __shfl_up_sync(unsigned, T v, int) {
    return v;
}
template <class T> T __shfl_xor_sync(unsigned, T v, int) {
    return v;
}

// Some checks preprocess the whole kernel before including host math headers.
extern "C" {
float fmaf(float, float, float);
float sqrtf(float);
float expf(float);
float logf(float);
float nextafterf(float, float);
float fabsf(float);
float cosf(float);
float sinf(float);
float atan2f(float, float);
float fminf(float, float);
float fmaxf(float, float);
double sqrt(double);
double fmin(double, double);
double fmax(double, double);
float hypotf(float, float);
}
double exp(double);
double log(double);
float powf(float, float);
double cos(double);
double sin(double);
double acos(double);
float acosf(float);
float rsqrtf(float);
void sincosf(float, float *, float *);
#ifndef SOSFUSE2_TEST_CUDA_SCALAR_H
// The fast-math specialization redirects expf, sinf and cosf to these
// intrinsics. Only parse them here. CPU libm does not model their accuracy.
float __expf(float);
float __sinf(float);
float __cosf(float);
#endif
#endif // !SOSFUSE2_TEST_WARP

#endif // SOSFUSE2_TEST_CUDA_STUB_H
