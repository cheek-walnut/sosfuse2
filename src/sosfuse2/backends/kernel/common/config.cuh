#pragma once

// Core compile-time constants and math mode shared by every CUDA kernel.
// Host definitions: solve/transport_program.py, backends/sh_layout.py, foundation/top.py.

// Fixed optical component order: air, tropo_aerosol, o3, no2, o4 (atmosphere/components.py).
#define NCOMP 5

// NVRTC provides math builtins without headers, but not <cstdint>.
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef long long int64_t;
typedef int int32_t;
typedef unsigned char uint8_t;

// Stage-1 FASTMATH (backends/flags.py): intrinsic exp/sin/cos across the translation unit.
// Defined before the first device function so every helper uses the same math mode.
#ifdef SOSFUSE2_FASTMATH
#define expf __expf
#define sinf __sinf
#define cosf __cosf
#endif

// Device-only approximate PTX ex2 and split log2 used by fast_warm.cu under FASTMATH.
#if defined(SOSFUSE2_FASTMATH) && defined(__CUDA_ARCH__)
#define SLIM_FASTMATH 1
#else
#define SLIM_FASTMATH 0
#endif

// Wavelength specialization: 1 or 15.
#ifndef FW
#define FW 15
#endif

// Host test drivers use TW.
#define TW FW

// Aerosol record row stride: FW padded to float4 (16 for FW=15) for coalesced 32 B stores.
#define AERO_W (((FW + 3) / 4) * 4)

// Transported spherical-harmonic order: 16, 24 or 32.
// Warp width (32), the m=32 cosine slot and the degree-32 Mie expansion stay fixed.
#ifndef SH_L
#define SH_L 32
#endif
#define K ((SH_L + 1) * (SH_L + 2) / 2)

// Source and moment row counts (backends/sh_layout.py).
#ifdef AEROSOL_POL
// 12 E and 9 B modes per aerosol layer follow the scalar rows; see polarization.cuh.
#define POL_E 12
#define POL_MODES 21
#define POL_SCRATCH_F 126
#define SRC_ROWS (10 + K + POL_MODES)
#define SRC_ROWS_ST (10 + 2 * (K + POL_MODES))
#define NMOM (4 + K + POL_MODES)
#else
#define SRC_ROWS (10 + K)
#define SRC_ROWS_ST (10 + 2 * K)
#define NMOM (4 + K)
#endif
#define KPAD (((K + 31) / 32) * 32)
// Per-warp Y scratch also holds 162 floats for fused first-light ground shading.
#define YPAD (K > 162 ? K : 162)

#define PI 3.14159265358979323846f

// Smallest normal FP32 (FLT_MIN). Traces below it stay in linear interpolation only.
// CuPy builds with -ftz=true; numpy_reference.py runs under flush_to_zero() to match.
#define TRACE_MIN 1.17549435e-38f

#define RAY_CONST_F 15

#ifndef SKIP_TAU
#define SKIP_TAU 1e-7f
#endif

// Fast-transport layout defaults (overridden by backends/sh_layout.py::FastTransport.defines).
#ifndef FAST_WAVE_STRIDE
#define FAST_WAVE_STRIDE (2 * ((FW + 1) / 2))
#endif
#ifndef FAST_BATCH
#define FAST_BATCH 1
#endif
#ifndef FAST_THREADS
#define FAST_THREADS 128
#endif

// Default phase/first/boundary selectors so individual kernel files parse standalone.
#ifndef K_FIRST
#define K_FIRST 0
#endif
#ifndef K_PHASE
#define K_PHASE 0
#endif
#ifndef K_BOUNDARY
#define K_BOUNDARY 0
#endif

// Compile-time physical capabilities. Inactive fields stay valid arguments without changing layouts.
struct ProfilePolicy {
#ifdef SH_COMBINE
    static constexpr bool combined_sh = true;
#else
    static constexpr bool combined_sh = false;
#endif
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

// Optional stratospheric field accessors to keep kernel bodies free of #ifdef STRATO noise.
template <class Point>
__device__ __forceinline__ float point_strato_prof(const Point &p) {
#ifdef STRATO
    return p.st_prof;
#else
    (void)p;
    return 0.f;
#endif
}

template <class Point>
__device__ __forceinline__ float point_strato_sc(const Point &p) {
#ifdef STRATO
    return p.st_sc;
#else
    (void)p;
    return 0.f;
#endif
}
