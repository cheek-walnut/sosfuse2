// Trace one ray with both first-light ground paths. Constant air and phase
// functions give a scalar solution at every node, including the shadow cut.
// The host warp exchanges floats and executes the kernel's actual barriers.
#include "cuda_block.h"

extern "C" { float4 shared_vectors[25000]; }
#include "kernel.cu"

constexpr double pi = 3.141592653589793;
constexpr double isotropic = 1. / (4. * pi);
constexpr double strato_phase = .2;

// The first segment uses t = length * u^2. The second approaches its
// lower endpoint with the opposite mapping. Check the prefix across both.
static double expected(int w, int nq) {
    const double beta = .01 * (w + 1);
    double sum = 0.;
    for (int i = 0; i < nq; ++i) {
        const double u = (i + .5) / nq;
        for (int seg = 0; seg < 2; ++seg) {
            const double v = seg ? 1. - u : u;
            const double t = seg ? 5. - 3. * v * v : 2. * v * v;
            const double ds = 2. * (seg ? 3. : 2.) * v / nq;
            const double lit = t > .9 && t < 1.3 ? 0. : 1.;
            const double h = 1. + t;
            // One unit ground direction per cell. The same phase multiplies
            // the beam when lit. Both transverse components receive half.
            double scatter = .05 * std::exp(-h / 3.) * isotropic;
#ifdef STRATO
            scatter += .03 * std::exp(-.5 * (h - 4.) * (h - 4.)) * strato_phase;
#endif
            sum += ds * std::exp(-t * beta) * (lit * beta / (8. * pi) + .5 * (lit + 1.) * scatter);
        }
    }
    return sum;
}

// Check the wide broadcast including a tail of three directions. The second
// phase is a linear function, so linear interpolation reproduces it exactly.
static int check_tables() {
    constexpr int rays = 19, ti = 31;
    constexpr int size = HG_NODES * HG_NODES * FAST_WAVE_STRIDE;
    const int owners[] = {0};
    const int64_t offsets[] = {0, rays};
    float dirs[3 * rays], values[rays * FW];
    std::vector<float> scalar(size);
    for (int j = 0; j < rays; ++j) {
        dirs[3*j] = .8 * std::cos(.57 * j);
        dirs[3*j+1] = .8 * std::sin(.57 * j);
        dirs[3*j+2] = .6;
        for (int w = 0; w < FW; ++w)
            values[j * FW + w] = (j + 1.) * (w + 1.) * .001;
    }
#ifdef STRATO
    std::vector<float2> pair(size);
    std::vector<float> phase((33 + STRATO_LUT_BINS + 1) * FW);
    for (int i = 0; i <= STRATO_LUT_BINS; ++i)
        for (int w = 0; w < FW; ++w)
            phase[(33 + i) * FW + w] = .1 + .04 * (i * 2. / STRATO_LUT_BINS - 1.) + .002 * w;
#endif
    // Generate a complete azimuth row. The final block has idle lanes,
    // including a half-warp in the padded FW15 layout.
    constexpr int rows = FAST_THREADS / FAST_WAVE_STRIDE;
    blocks(FAST_THREADS, 1, 1, [&] {
        blockIdx.y = ti;
        for (int z = 0; z * rows < HG_NODES; ++z) {
            blockIdx.z = z;
            hg_direction_table(owners, offsets, dirs, values, .5f, scalar.data());
#ifdef STRATO
            hg_strato_direction_table(owners, offsets, dirs, values, phase.data(), .5f, pair.data());
#endif
        }
    });
    const double theta = (ti - 2) * pi / HG_ANGLE_BINS;
    for (int p = 0; p < HG_NODES; ++p) {
        const double phi = (p - 2) * pi / HG_ANGLE_BINS;
        for (int w = 0; w < FW; ++w) {
            double expected_hg = 0., expected_mie = 0.;
            for (int j = 0; j < rays; ++j) {
                const double a = std::cos(theta) * dirs[3*j+2] + std::sin(theta) * std::cos(phi) * dirs[3*j];
                const double b = std::fabs(std::sin(theta) * std::sin(phi)) * dirs[3*j+1];
                for (double x : {a + b, a - b}) {
                    const double weight = .5 * values[j * FW + w];
                    expected_hg += weight * .75 / (4. * pi * std::pow(1.25 - x, 1.5));
                    expected_mie += weight * (.1 + .04 * x + .002 * w);
                }
            }
            const int index = (ti * HG_NODES + p) * FAST_WAVE_STRIDE + w;
            if (!(std::fabs(scalar[index] - expected_hg) <= 1.e-5 * expected_hg))
                return 2;
#ifdef STRATO
            if (pair[index].x != scalar[index] || !(std::fabs(pair[index].y - expected_mie) <= 1.e-5 * expected_mie))
                return 3;
#endif
        }
    }

    // At every integer knot the filtered spline must recover the input.
    const auto signal = [](int i) { return .7 + .2 * std::sin(.043 * i); };
    for (int i = 0; i < size; ++i) {
        scalar[i] = signal(i);
#ifdef STRATO
        pair[i] = float2{scalar[i], (float)signal(size - i)};
#endif
    }
    blocks(FAST_THREADS, 1, 1, [&] {
        hg_bspline_prefilter(1, scalar.data());
#ifdef STRATO
        hg_strato_bspline_prefilter(1, pair.data());
#endif
    });
    const float *cells[] = {scalar.data()};
    FirstPoint point{};
    point.sw[0] = 1.f;
    for (int t = 0; t <= HG_ANGLE_BINS; ++t)
        for (int p = 0; p <= HG_ANGLE_BINS; ++p)
            for (int w = 0; w < FW; ++w) {
                point.mu = (float)t;
                point.exd = (float)p;
                const int i = ((t + 2) * HG_NODES + p + 2) * FAST_WAVE_STRIDE + w;
                const float hg_value = ground_hg_at(cells, point, w);
                if (!(std::fabs(hg_value - signal(i)) <= 1.e-6))
                    return 4;
#ifdef STRATO
                const float2 *layers[] = {pair.data()};
                const float2 both = ground_hg_at(layers, point, w);
                if (both.x != hg_value || !(std::fabs(both.y - signal(size - i)) <= 1.e-6))
                    return 5;
#endif
            }
    return 0;
}

int main() {
    if (int error = check_tables()) {
        std::fprintf(stderr, "ground table check %d failed\n", error);
        return error;
    }
    const float origin[] = {0, 0, 6372, 1, 6372}, d[] = {0, 0, 1};
    const float basis[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const RayGeometry ray{6372.f, .9f, 1.3f};
    const PathEdge edges[] = {{0, 2}, {2, 3}, {5, 0}};
    const uint32_t offsets[] = {0, 3};
    const uint16_t lower = 1;
    const float heights[] = {0, 80}, angles[] = {0, 3.15f};
    const float solar[4 * NCOMP] = {}, gm[4 * 4 * FW] = {};
    const int64_t ground_off[] = {0, 1, 2, 3, 4};
    const float directions[] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1};
    float profile[3 * PROFILE_N] = {}, ext[NCOMP * FW] = {}, asca[FW];
    for (int i = 0; i < PROFILE_N; ++i)
        profile[3 * i] = 1.f;
    for (int w = 0; w < FW; ++w) {
        ext[w] = .01f * (w + 1);
        asca[w] = .05f;
    }
    std::vector<float> ground(4 * FW, 1.f);
    constexpr int size = HG_NODES * HG_NODES * FAST_WAVE_STRIDE;
#ifdef STRATO
    std::vector<float2> table(size, float2{float(isotropic), float(strato_phase)});
    std::vector<float> phase((33 + 16385) * FW, strato_phase), scattering(FW, .03f);
    const float st_ext[FW] = {};
#else
    std::vector<float> table(size, isotropic);
#endif
    const decltype(table)::value_type *pages[] = {table.data(), table.data(), table.data(), table.data()};
    for (int nq : {3, FAST_BATCH + 1, 34}) {
        std::vector<float> u(nq), weights(nq, 1.f / nq);
        for (int i = 0; i < nq; ++i)
            u[i] = (i + .5f) / nq;
        for (bool lookup : {false, true}) {
            alignas(16) float output[4 * FW];
            for (float &x : output)
                x = -1.f;
            blocks(32, 1, 1, [&] {
                Transport<Sample> k{};
                k.lane = k.tid = host_lane;
                k.warp = 0;
                k.nwarps = 1;
                k.nh = k.nc = k.nsh = k.nsx = 2;
                k.nq = nq;
                k.starts = origin;
                k.dirs = d;
                k.targets = basis;
                k.ray_geometry = &ray;
                k.edge_off = offsets;
                k.edges = edges;
                k.lower = &lower;
                k.gu = u.data();
                k.gw = weights.data();
                k.h = k.sun_h = heights;
                k.chi = angles;
                k.sun_col = solar;
                k.profile = {3.f, nullptr, profile, 3, 1.f, 4.f, 1.f, 1.f};
                k.ext = ext;
                k.asca = asca;
                k.gm = gm;
                k.goff = lookup ? nullptr : ground_off;
                k.gdir = directions;
                k.gval = lookup ? reinterpret_cast<const float *>(pages) : ground.data();
#ifdef STRATO
                k.st_sun_col = solar;
                k.st_ext = st_ext;
                k.st_sca = scattering.data();
                k.st_chi = phase.data();
#endif
                k.ray_rads = output;
                k.moments = k.moment_error = output;  // bind_shared computes the first cell's base
                k.bind_shared(0, 0, reinterpret_cast<float *>(shared_vectors));
                k.trace_fast_first_ray(0, 0, 0);
            });
            for (int w = 0; w < FW; ++w) {
                const double transverse = expected(w, nq);
                for (int k = 0; k < 4; ++k) {
                    const double want = k < 2 ? transverse : 0.;
                    const double got = output[4 * w + k];
                    if (!std::isfinite(got) || std::fabs(got - want) > 1.e-5 * std::fabs(want)) {
                        std::fprintf(stderr, "nq=%d table=%d wave=%d component=%d got=%g want=%g\n",
                                     nq, lookup, w, k, got, want);
                        return 1;
                    }
                }
            }
        }
    }
}
