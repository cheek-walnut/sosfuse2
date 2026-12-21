// Two radial rays in one warp, along +z and +x. One is always sunlit.
// For the other, a wavelength-dependent limb cuts the ray at a known height.
// Constant density makes the attenuated integral analytic even on a stretched path.
#include "cuda_warp.h"

Dim blockIdx{}, threadIdx{}, blockDim{32, 1, 1};
extern "C" { float4 shared_vectors[25000]; }
#define threadIdx (Dim{host_lane, 0, 0})
#include "kernel.cu"
#include "../backends/refracted.cu"

static constexpr double pi = 3.141592653589793;
static constexpr int stride = ProfilePolicy::strato ? SRC_ROWS_ST : SRC_ROWS;

static int trace(int mode, bool combine) {
    const int64_t cells[] = {0, 1, 2}, off[] = {0, 0, 0, 0, 0};
    const float starts[] = {0, 0, 6372, 1, 6372, 6372, 0, 0, 1, 6372};
    const float basis[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float dirs[] = {0, 0, 1, 1, 0, 0}, axis[] = {0, 1, 0, 0, 1, 0};
    const RayGeometry rays[] = {{6372.f, 0.f, 0.f}, {6372.f, 0.f, 0.f}};
    const PathEdge edges[] = {{0, 2}, {2, 3}, {5, 0}, {0, 2}, {2, 3}, {5, 0}};
    const uint32_t offsets[] = {0, 3, 6};
    const uint16_t lower[] = {1, 1};
    const int classes[] = {0, 0}, counts[] = {2}, rows[] = {0};
    const float knots[] = {0, 0, 0, 1.25f, 1, 5, 0, 0, 1.25f, 1,
                            0, 0, 0, 1.25f, 1, 5, 0, 0, 1.25f, 1};
    // Six Gauss-Legendre nodes on [0,1]. The two segments have opposite orientations.
    const float u[] = {.033765243f, .169395307f, .380690407f, .619309593f, .830604693f, .966234757f};
    const float wu[] = {.085662246f, .180380787f, .233956967f, .233956967f, .180380787f, .085662246f};
    const float height[] = {0, 80}, root[] = {0, std::sqrt(80.f)}, angle[] = {0, 3.15f};
    const float density[] = {1, 1}, recurrence[K] = {}, zero[FW] = {}, gm[4 * 4 * FW] = {};
    const float base[4 * NCOMP] = {};
    const bool dark = mode & 2;
    const float cut = dark ? .2f : std::sqrt(2.f * 12744.f) / 6373.f;
    const float shift[] = {cut, cut, dark ? cut : 0.f, dark ? cut : 0.f};
    float fields[2 * 4 * 8] = {}, profile[3 * PROFILE_N] = {}, ext[NCOMP * FW] = {};
    int table[FW];
    for (int i = 0; i < 8; ++i)
        fields[8 * i + 1] = 1.f;
    for (int i = 0; i < PROFILE_N; ++i)
        profile[3 * i] = 1.f;
    std::vector<float> phase((33 + STRATO_LUT_BINS + 1) * FW);
    std::vector<float> source(4 * stride * FW), combined(4 * K * FW);
    for (int w = 0; w < FW; ++w) {
        table[w] = w % 2;
        ext[w] = .01f * (w + 1);
        for (int c = 0; c < 4; ++c) {
            // A unit Y00 coefficient split across the two layers.
            source[(c * stride + 10) * FW + w] = ProfilePolicy::strato ? .6f : 1.f;
            if constexpr (ProfilePolicy::strato)
                source[(c * stride + 10 + K) * FW + w] = .4f;
            combined[c * K * FW + w] = 1.f;
        }
    }

    int crossings[2 * FW];
    float result[2 * FW * 4];
    std::fill_n(crossings, 2 * FW, -1);
    std::fill_n(result, 2 * FW * 4, -1.f);
    run_warp([&] {
        refracted_rays(0, 2, mode, cells, 2, starts, basis, dirs, rays, offsets, edges, lower,
                       classes, axis, knots, counts, rows, 0, 1, 2, 6, u, wu, 2, 2, height, angle,
                       density, density, recurrence, recurrence, recurrence, ext, zero, gm, off,
                       nullptr, nullptr, 0.f, 0.f, 3.f, profile, 3, 1.f, nullptr, zero, zero,
                       phase.data(), density, 4.f, 1.f, 1.f, table, height, root, shift,
                       K_FIRST ? fields : nullptr, 2, 2, 0, .0125f, height, base, base, 2, 2,
                       K_FIRST ? nullptr : source.data(), combine ? combined.data() : nullptr,
                       result, crossings);
    });
    const double stretch = mode & 1 ? 1.25 : 1.;
    for (int ray = 0; ray < 2; ++ray)
        for (int w = 0; w < FW; ++w) {
            const int index = ray * FW + w;
            const double beta = .01 * (w + 1);
            const double start = !K_FIRST || !ray ? 0. : dark ? 5. : table[w] ? 0. : 1.;
            const double amplitude = K_FIRST ? 1. / (8. * pi) : .5 / (std::sqrt(4. * pi) * beta);
            const double value = amplitude * (std::exp(-beta * stretch * start) - std::exp(-beta * stretch * 5.));
            const int count = start == 1. ? 1 : 0;
            if (crossings[index] != count) {
                std::fprintf(stderr, "mode=%d ray=%d wave=%d crossings=%d want=%d\n",
                             mode, ray, w, crossings[index], count);
                return 1;
            }
            for (int k = 0; k < 4; ++k) {
                const double got = result[4 * index + k];
                const double want = k == 1 || k == 2 * ray ? value : 0.;
                if (!(std::fabs(got - want) <= 1.e-5 * std::fabs(want))) {
                    std::fprintf(stderr, "mode=%d combined=%d ray=%d wave=%d component=%d got=%g want=%g\n",
                                 mode, combine, ray, w, k, got, want);
                    return 2;
                }
            }
        }
    return 0;
}

int main() {
    for (int curved : {0, 1}) {
        if (int error = trace(curved, false))
            return error;
        if (int error = trace(curved | (K_FIRST ? 2 : 4), !K_FIRST))
            return error;
    }
}
