#include "cuda_scalar.h"
#include "kernel.cu"

extern "C" float profile_c(float h, const float *t, int k) {
    return profile_value(h, t, k);
}
extern "C" void sample_c(const double *p, const double *d, const float *B, const float *dl, double a,
                         double b, int lower, double gu, double gw, const float *h, int nh, const float *chi,
                         int nc, float height, const float *sun_h, int nsh, const float *sun_col, int nsx,
                         const float *table, int mask, float air_surface, float *out) {
    ProfileParams profile{height, sun_h + nsh, table, mask, air_surface};
    double r0 = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    float origin[] = {(float)p[0], (float)p[1], (float)p[2], (float)(r0 - 6371.), (float)r0};
    float dir[] = {(float)d[0], (float)d[1], (float)d[2]};
    PathEdge edges[] = {{(float)a, (float)(b - a)}, {(float)b, 0.f}};
    RayGeometry ray{(float)(p[0] * d[0] + p[1] * d[1] + p[2] * d[2]), 0.f, 0.f};
    Sample s{};
    point(s, origin, dir, B, dl, 0.f, path_segment(origin, ray, edges, lower), gu, gw, h, nh, chi, nc,
          profile, sun_h, nsh, sun_col, nsx, false);
    out[0] = s.h;
    for (int k = 0; k < 3; k++)
        out[k + 1] = s.prof[k];
}
