// Helpers appended to the common Metal header for observer queries.

inline float beta(Density v, float4 ext, float e4) {
    float4 p = v.p * ext;
    return (((p.x + p.y) + p.z) + p.w) + v.o4 * e4;
}
inline void accumulate(float4 block, thread float4 &total, thread float4 &correction) {
    float4 y = ftz(block - correction);
    float4 updated = ftz(total + y);
    correction = ftz(ftz(updated - total) - y);
    total = updated;
}
inline float sum4(float4 x) {
    return ((x.x + x.y) + x.z) + x.w;
}
template <int nc, int w, int stride, typename F> inline float4 corners(F p) {
    return ftz(float4(p[0], p[stride * w], p[nc * stride * w], p[(nc + 1) * stride * w]));
}
