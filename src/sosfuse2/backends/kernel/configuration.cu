// Map of this file. tests/test_kernel_guide.py keeps the map, the section markers and the entry
// point comments in step with the code and prints them again after a change; docs/KERNEL.md
// explains how to use them. A section starts at a marker, a comment line of four dashes, the
// section name and four dashes, and ends at the next marker; markers indented by four spaces group
// the declarations in Transport. An entry point is a function the host launches by name. The
// comment above it gives the preprocessor conditions around it and the earlier sections whose names
// its section uses; docs/KERNEL.md lists the host functions that name it.
//
//  1 Compile-time configuration
//  2 Scalar helpers, profile grid and phase tables: strato_lut_build
//  3 Sample records and SH basis
//  4 Profile evaluation and optical-depth integration
//  5 Ray and segment traversal
//  6 Quadrature point geometry
//  7 Query owner cells and ground direction tables: query_owners, hg_direction_table,
//      hg_bspline_prefilter, hg_strato_direction_table, hg_strato_bspline_prefilter
//  8 Transport policy
//  9 Quadrature nodes and corner SH contraction
// 10 Ground phase sums
// 11 Sample views
// 12 Batched Simpson panels
// 13 Fused transport
//      13.1 Ground sums of one sample
//      13.2 Boundary light and query output
//      13.3 Ray state, ray tracing and source start
//      13.4 Corner shading
//      13.5 Attenuation, accumulation and segment integration
//      13.6 Cell selection and shared memory
//      13.7 Ray order, cell projection and ray publication
//      13.8 Fast first-light ray
//      13.9 Cell loops and run
// 14 Ray setup and record access
// 15 Ground and boundary contributions
// 16 Corner shading and cache reuse
// 17 Segment integration and sample accumulation
// 18 Cell storage, scheduling and projection
// 19 Fast first-light integration
// 20 Fused launch and cell loops: sos_fused
// 21 Ray projection: fl_project, sh_project
// 22 Column-record aerosol producer: sos_vprod_y, sos_vprod
// 23 Fast warm producers: sh_query_ray, vp_c0cp_chunk, sos_vprod_direct, sh_direction_table
// 24 Fast warm profile and trace arithmetic
// 25 Angular interpolation for warm rays
// 26 Warm tensor interpolation
// 27 Fast warm ray consumer: sos_fast_slim
// 28 Chunk projection: sos_slim_proj

// ---- Compile-time configuration ----
// Read Kernel.transport_options in solve/source_solver.py for the host definitions.
// FW counts wavelengths and K counts triangular SH coefficients. See sh_layout.py for strides.
// Keep the component order in sync with numpy_reference.py (extinction_profile).

// Fixed component order: air, tropo_aerosol, o3, no2, o4 (atmosphere/components.py).
#define NCOMP 5
#ifdef SLIM
#define SLIM_ON 1
#else
#define SLIM_ON 0
#endif
// Split transport (SOSFUSE2_KSPLIT, solve/ksplit.py): PROD (producer) keeps geometry, tag cache, SH
// contraction and m-reduction, writes own_aero per corner, and compiles out the
// tensor/log/attenuation/Kahan/boundary/projection and moment/flux epilogue (its outputs are not
// meaningful); SLIM (consumer) reads own_aero instead.
#ifdef PROD
#define PROD_ON 1
#else
#define PROD_ON 0
#endif
// RECORD (light column record pass, SINV mode 1): no SH contraction (as SLIM), no
// tensor/boundary/projection/epilogue (as PROD); only geometry, the Simpson prefix and the column
// write. Same column values as the full kernel's mode 1.
#ifdef RECORD
#define REC_ON 1
#else
#define REC_ON 0
#endif
#define NOSH_ON (SLIM_ON || REC_ON)
// The SLIM consumer reads the PROD aerosol of the combined SH plane and has no stratospheric
// contraction of its own (source_solver.Kernel.raw_kernel compiles every warm STRATO FW15 unit with
// SH_COMBINE).
#if SLIM_ON && defined(STRATO) && !defined(SH_COMBINE)
#error E_SLIM_REQUIRES_SH_COMBINE
#endif
// SLIM_RAYS only publishes ray_rads; sos_slim_proj projects them (source_solver.Kernel.slim_rays in
// solve/ksplit.py builds it with ray limits).
#if defined(SLIM_RAYS) && !defined(LAUNCH_RAY_LIMIT)
#error E_SLIM_RAYS_REQUIRES_RAY_LIMIT
#endif
#define NOOUT_ON (PROD_ON || REC_ON)
// NVRTC, CUDA 12. FW is specialized to 1 or 15. Fast math and FMA contraction only through the
// stage-1 options (source_solver.Kernel: --fmad, --prec-div/--prec-sqrt and SOSFUSE2_FASTMATH
// below). The cell loop assigns one cell or cell part per block,
// one ray/warp. No floating-point atomics: the only atomics are integer counters (ray queue, cell
// and split completion) that hand out work; every sum keeps a fixed order. NVRTC: math builtins
// available without headers.
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef long long int64_t;
typedef int int32_t;
typedef unsigned char uint8_t;
// Stage-1 FASTMATH (source_solver.Kernel stage1): intrinsic exp/sin/cos for the whole unit. Defined
// before the first device function so the math mode does not depend on where a function sits in
// this file.
#ifdef SOSFUSE2_FASTMATH
#define expf __expf
#define sinf __sinf
#define cosf __cosf
#endif
// The slim transport's approximate PTX and split logarithm are device-only.
#if defined(SOSFUSE2_FASTMATH) && defined(__CUDA_ARCH__)
#define SLIM_FASTMATH 1
#else
#define SLIM_FASTMATH 0
#endif
#ifndef FW
#define FW 15
#endif
#ifdef LAYERED_AIR
// Homogeneous air shells (-DLAYERED_AIR, section "Profile evaluation and optical-depth integration")
// exist for pure Rayleigh air at one wavelength, in the general first-order kernel, the FAST_WARM
// kernel and the warm passes of the fast transport without point records (sos_vprod_y, sos_fast_slim
// and sos_slim_proj: a state with shells has no aerosol, so no kernel numbers the points of a ray).
#if defined(STRATO) || defined(AEROSOL_2L) || defined(TROPO_MIE) || defined(SINV) ||               \
    defined(FAST_FIRST) || defined(SH_ANGLE_BINS) || defined(WARM_RAYSPLIT) ||                     \
    defined(EXP_SECTION_CLOCKS) || FW != 1 || (!K_FIRST && !defined(FAST_WARM)) ||                 \
    (defined(FAST_VPROD_ON) && K_PHASE == 2)
#error E_LAYERED_AIR_ROLE
#endif
#endif
// Aerosol record row stride: FW padded to a multiple of 4 floats (16 for FW 15) so VPROD stores one
// float4 per thread and fills 32 B sectors. The pad lane is written as 0 by VPROD,
// never written by PROD and never read.
#define AERO_W (((FW + 3) / 4) * 4)
// Transported SH order: 16, 24 or 32 (sh_layout.kernel_source defines it below 32). The warp width,
// the m=32 cosine table entry and the single-scattering Mie expansion stay at 32 for every order.
#ifndef SH_L
#define SH_L 32
#endif
#if SH_L != 16 && SH_L != 24 && SH_L != 32
#error E_SH_L: SH_L must be 16, 24 or 32
#endif
#define K ((SH_L + 1) * (SH_L + 2) / 2)
// Rows per cell of src (source_solver.Kernel source layout): 10 + K, and 10 + 2K with the
// stratospheric SH plane; 4 + K moments.
#define SRC_ROWS (10 + K)
#define SRC_ROWS_ST (10 + 2 * K)
#define NMOM (4 + K)
// Per-warp Y row: fused first-light ground shading borrows it for 162 floats (sh_layout.workspace).
#define YPAD (K > 162 ? K : 162)
#define PI 3.14159265358979323846f
// Smallest normal float (FLT_MIN). Traces below it are excluded from log-space moments; NaN fails
// >= as well. The trace itself compares the same under FTZ, but subnormal terms inside it do not:
// CuPy always builds with -ftz=true, so numpy_reference.py runs transport under flush_to_zero() to
// match.
#define TRACE_MIN 1.17549435e-38f
// Phase zero uses global rows for first light, split rays and fast or FW15 warm transport.
#if K_PHASE == 0 && (K_FIRST || defined(WARM_RAYSPLIT) || FW == 15 || defined(FAST_WARM))
#define ACC_IN_GLOBAL
#endif
// FastTransport supplies the active role, strides and batch size. The defaults
// are used only to parse inactive template members in other translation units.
#ifndef FAST_WAVE_STRIDE
#define FAST_WAVE_STRIDE (2 * ((FW + 1) / 2))
#endif
#ifndef FAST_BATCH
#define FAST_BATCH 1
#endif
#if K_FIRST && (K_PHASE == 0 || defined(FAST_FIRST))
#define SOS_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#endif
#ifndef SKIP_TAU
#define SKIP_TAU 1e-7f
#endif
// Longest cells first; FW15 warm also uses the two-part cell reduction.
#if !K_FIRST && !(defined(WARM_RAYSPLIT) && K_PHASE == 0)
#define LPT_ACTIVE
#endif
#if defined(LPT_ACTIVE) && FW == 15 && (defined(STRATO) || !defined(EXP_SECTION_CLOCKS))
#define SPLIT_ACTIVE
#endif
#define SPLIT_S 2
// First-light phases 0/2 share the existing tropo+strato ground loop.
#if defined(STRATO) && K_FIRST && (K_PHASE == 0 || K_PHASE == 2)
#define GF_ON
#endif
// Instrumentation uses unsplit transport; warm split is an internal consumer role.
#if defined(WARM_RAYSPLIT) && defined(EXP_SECTION_CLOCKS)
#error E_FL_RAYSPLIT_REQUIRES_ACC_GLOBAL_NO_CLOCKS
#endif
#if K_PHASE == 0 && ((K_FIRST && !defined(EXP_SECTION_CLOCKS)) || (!K_FIRST && defined(WARM_RAYSPLIT)))
#define FL_SPLIT_ON
#endif
#ifndef SOS_LAUNCH_BOUNDS
#define SOS_LAUNCH_BOUNDS
#endif
#ifndef GFG
#define GFG 8
#endif
#ifdef EXP_SECTION_CLOCKS
#define SECTION_PARAM , unsigned long long *section_clocks
#define SECTION_BEGIN()                                                                            \
    if (lane == 0) {                                                                               \
        section_begin = clock64();                                                                 \
    }
#define SECTION_BEGIN_IF(cond)                                                                     \
    if (lane == 0 && (cond)) {                                                                     \
        section_begin = clock64();                                                                 \
    }
#define SECTION_END(k)                                                                             \
    if (lane == 0) {                                                                               \
        section_cycles[k] += clock64() - section_begin;                                            \
    }
#define SECTION_END_IF(k, cond)                                                                    \
    if (lane == 0 && (cond)) {                                                                     \
        section_cycles[k] += clock64() - section_begin;                                            \
    }
#define SECTION_SYNC(op)                                                                           \
    do {                                                                                           \
        unsigned long long barrier_begin = 0;                                                      \
        if (lane == 0)                                                                             \
            barrier_begin = clock64();                                                             \
        op;                                                                                        \
        if (lane == 0)                                                                             \
            section_cycles[6] += clock64() - barrier_begin;                                        \
    } while (0)
#else
#define SECTION_PARAM
#define SECTION_BEGIN()
#define SECTION_BEGIN_IF(cond)
#define SECTION_END(k)
#define SECTION_END_IF(k, cond)
#define SECTION_SYNC(op) op
#endif
#define KPAD (((K + 31) / 32) * 32)
#ifndef LUT_ONLY
struct LMTable {
    unsigned char l[K], m[K];
    __device__ constexpr LMTable() : l(), m() {
        int k = 0;
        for (int a = 0; a <= SH_L; a++)
            for (int b = 0; b <= a; b++) {
                l[k] = (unsigned char)a;
                m[k] = (unsigned char)b;
                k++;
            }
    }
};
__constant__ LMTable LM = LMTable();
#endif
// TW is the local width. GW maps a local wavelength to its global index.
#define TW FW
#define GW(w) w
#define RAY_CONST_F 15

// Compile-time capabilities; inactive fields remain valid arguments without changing
// the layout of the shared point records.
struct ProfilePolicy {
#ifdef STRATO
    static constexpr bool strato = true;
#else
    static constexpr bool strato = false;
#endif
#ifdef AEROSOL_2L
    static constexpr bool two_layer = true;
#else
    static constexpr bool two_layer = false;
#endif
#ifdef TROPO_MIE
    static constexpr bool tropo_mie = true;
#else
    static constexpr bool tropo_mie = false;
#endif
};

