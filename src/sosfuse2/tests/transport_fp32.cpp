#include "cuda_scalar.h"
#include "kernel.cu"

extern "C" void panels(const float *p, const RayGeometry *r, const PathEdge *edges, int low, int n,
                       const float *u, float *height, float *width, int *lit) {
    const auto path = path_segment(p, *r, edges, low);
    float prev = path.start();
    for (int i = 0; i < n; ++i) {
        const float x = path.node(u[i]);
        height[i] = path.height(x);
        width[i] = path.width(prev, x);
        lit[i] = path.lit(x);
        prev = x;
    }
}
extern "C" void harmonics(float mu, float st, const float *aa, const float *bb, const float *dd, float *out) {
#if defined(__aarch64__)
    unsigned long save;
    asm volatile("mrs %0, fpcr" : "=r"(save));
    const unsigned long flush = save | (1ul << 24);
    asm volatile("msr fpcr, %0" ::"r"(flush) : "memory");
#elif defined(__SSE__)
    unsigned save, flush;
    asm volatile("stmxcsr %0" : "=m"(save));
    flush = save | (1u << 15);
    asm volatile("ldmxcsr %0" ::"m"(flush) : "memory");
#endif
    for (int lane = 0; lane < 32; ++lane)
        sh_basis(mu, st, lane, out, aa, bb, dd);
#if defined(__aarch64__)
    asm volatile("msr fpcr, %0" ::"r"(save) : "memory");
#elif defined(__SSE__)
    asm volatile("ldmxcsr %0" ::"m"(save) : "memory");
#endif
}
extern "C" float projected(float *values, int n) {
    ProjectionSum sum{};
    for (int i = 0; i < n; ++i)
        sum.add(values[i]);
    return sum.value();
}
