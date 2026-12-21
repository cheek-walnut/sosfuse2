// Run the actual warm consumer for a radial ray in a constant atmosphere.
// Isotropic source tensors reduce the answer to one scalar per wavelength.
// The four unequal corner values exercise trace interpolation and both aerosol layouts.
#include <limits>
#include "cuda_block.h"

extern "C" { float4 shared_vectors[25000]; float2 staged_plane[1]; unsigned seen[128]; }
inline unsigned atomicOr(unsigned *, unsigned) { return 0; }
#include "kernel.cu"

static double moment(int cell, int wave) {
    return .2 + .13 * cell + .01 * wave;
}

static double aerosol(int cell, int wave, int slot) {
    if (cell >= 2)
        return 0.;
#ifdef SH_ANGLE_BINS
    return .12 + .004 * wave + .05 * cell;
#else
    return .12 + .004 * wave + .05 * cell + .003 * slot;
#endif
}

// On this ray the projected tensor is diag(1,1,0) times the weighted
// geometric mean. Use FP64, explicit physical distances and no kernel helpers.
static double expected(int w, int nq, bool boundary_only) {
    const double beta = .01 * (1 + w) + (ProfilePolicy::strato ? .025 : 0.);
    double sum = .5 * (.4 + .01 * w) * std::exp(-5. * beta);
    if (boundary_only)
        return sum;
    for (int piece = 0; piece < 2; ++piece) {
        for (int i = 0; i < nq; ++i) {
            const double u = (i + .5) / nq;
            const double v = piece ? 1. - u : u;
            const double t = piece ? 5. - 3. * v * v : 2. * v * v;
            const double ds = 2. * (piece ? 3. : 2.) * v / nq;
            const double upper = (1. + t) / 10.;
            double logs = 0.;
            for (int c = 0; c < 4; ++c) {
                const double rayleigh = (c < 2 ? 1. : .55) * moment(c, w);
                // The empty middle segment still occupies a direct record range.
                const double source = rayleigh + .5 * aerosol(c, w, 2 * piece * nq + i);
                logs += .5 * (c < 2 ? 1. - upper : upper) * std::log(source);
            }
            sum += ds * std::exp(logs - t * beta);
        }
    }
    return sum;
}

int main() {
    // Cell 0 is empty. The ray and the point records have nonzero global offsets.
    const int64_t cells[] = {1, 1, 2};
    const float starts[] = {0, 0, 0, 0, 0, 6372, 0, 0, 1, 6372};
    const float targets[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0};
    const float dirs[] = {0, 0, 0, 1, 0, 0};
    const RayGeometry rays[] = {{}, {6372, 0, 0}};
    const uint32_t offsets[] = {0, 3, 7};
    const PathEdge edges[] = {{}, {}, {}, {0, 2}, {2, 0}, {2, 3}, {5, 0}};
    const uint16_t lower[] = {0, 1};
    const float h[] = {0, 10}, chi[] = {0, (float)PI};
    const float hr[] = {1, .55f}, ha[] = {1, 0};
    const int32_t j[] = {0, 0};
    const float f[] = {0, .25f};
    const uint8_t hit[] = {0, 1};
    float columns[2 * NCOMP] = {}, table[3 * PROFILE_N] = {};
    columns[NCOMP] = 5;
    for (int i = 0; i < PROFILE_N; ++i)
        table[3 * i] = 1;
    float ext[NCOMP * FW] = {}, boundary[2 * FW];
    alignas(16) float src[4 * TransportPolicy::source_rows * FW] = {};
#ifdef STRATO
    float st_ext[FW];
    const float density[] = {.8f, 0}, st_col[] = {0, 5};
#endif
    for (int w = 0; w < FW; ++w) {
        ext[w] = .01f * (1 + w);
        boundary[w] = .3f + .01f * w;
        boundary[FW + w] = .7f + .01f * w;
#ifdef STRATO
        st_ext[w] = .025f;  // the broad Gaussian below rounds to unit density
#endif
        for (int c = 0; c < 4; ++c) {
            for (int k = 0; k < 3; ++k) {
#if K_PHASE == 2 && !defined(SH_ANGLE_BINS)
                src[(c * TransportPolicy::source_rows + k) * FW + w] = moment(c, w);
#else
                src[(c * FAST_WAVE_STRIDE + w) * 4 + k] = moment(c, w);
#endif
            }
        }
    }

    for (int nq : {3, FAST_BATCH + 1, 34}) {
        std::vector<float> u(nq), weights(nq, 1.f / nq);
        for (int i = 0; i < nq; ++i)
            u[i] = (i + .5f) / nq;
#ifdef SH_ANGLE_BINS
        constexpr int size = SH_NODES * SH_NODES * FAST_WAVE_STRIDE;
        std::vector<float> tables(4 * size);
        const float *pages[4];
        for (int c = 0; c < 4; ++c) {
            pages[c] = tables.data() + c * size;
            for (int k = 0; k < size; ++k)
                tables[c * size + k] = aerosol(c, k % FAST_WAVE_STRIDE, 0);
        }
        const float *records = reinterpret_cast<const float *>(pages);
#else
        std::vector<float> values(3 * nq * 4 * AERO_W, std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < 3 * nq; ++i) {
            if (i / nq == 1)
                continue;
            for (int c = 0; c < (FW == 1 ? 4 : 2); ++c)
                for (int w = 0; w < FW; ++w)
                    values[(i * 4 + c) * AERO_W + w] = aerosol(c, w, i);
        }
        const float *records = values.data();
#endif
        for (bool boundary_only : {false, true}) {
            alignas(16) float output[4 * FW];
            for (float &x : output)
                x = -1.f;
            blocks(FAST_THREADS, 1, 1, [&] {
                sos_fast_slim(2, 2, 2, nq, 1, 0, 1, 2 * nq, cells, starts, targets, dirs,
                              offsets, edges, lower, rays, j, f, columns, hit, u.data(), weights.data(),
                              h, chi, hr, ha, ext, h, 2, 3.f, .7f, src, boundary,
                              boundary_only ? nullptr : records, table, 3, 1.f, output
#ifdef STRATO
                              , st_ext, density, st_col, 0.f, 1.e5f, 1.f
#endif
                );
            });
            for (int w = 0; w < FW; ++w) {
                const double transverse = expected(w, nq, boundary_only);
                for (int k = 0; k < 4; ++k) {
                    const double want = k < 2 ? transverse : 0.;
                    const double got = output[4 * w + k];
                    if (!std::isfinite(got) || std::fabs(got - want) > 1.e-5 * std::fabs(want)) {
                        std::fprintf(stderr, "nq=%d boundary=%d wave=%d component=%d got=%g want=%g\n",
                                     nq, boundary_only, w, k, got, want);
                        return 1;
                    }
                }
            }
        }
    }
}
