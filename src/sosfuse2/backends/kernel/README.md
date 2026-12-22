# CUDA kernels

Run `python tools/try_kernel.py` from the repository root to measure per-kernel wall time and
check every stage's numerical error against a saved baseline.

## Where each kernel lives

Each top-level `.cu` file is a self-contained kernel family that `#include`s only the shared
building blocks it needs from `common/`. Each runtime program compiles only the file(s) required
for its pass, with `#line` directives pointing compiler and profiler diagnostics back to the
original file and line.

| `try_kernel.py` row | File | Entry points | What it does |
|---|---|---|---|
| `warm/sos_fast_slim`, `ground/sos_fast_slim`, `view/sos_fast_slim` | `fast_warm.cu` | `sos_fast_slim` | Main multiple-scattering ray integrator (1 warp/ray, batched Simpson panels, paired even/odd half-warps, log-space trace blend) |
| `warm/sh_direction_table`, `view/sh_direction_table`, `view/query_owners`, `warm/sos_vprod_direct`, `warm/vp_c0cp_chunk` | `fast_producers.cu` | `sh_direction_table`, `query_owners`, `vp_c0cp_chunk`, `sh_query_ray`, `sos_vprod_direct` | Aerosol source producers feeding `sos_fast_slim` (angular B-spline tables or direct SH contraction) |
| `first/sos_fused`, `view/sos_fused`, `first/hg_*` | `first_light.cu` | `sos_fused` (`-DFAST_FIRST`), `hg_direction_table`, `hg_bspline_prefilter`, `hg_strato_*` | Fast single-scattering ray integrator and ground Henyey-Greenstein B-spline tables |
| `first/fl_project`, `warm/sh_project`, `ground/sos_slim_proj` | `projection.cu` | `fl_project`, `sh_project`, `sos_slim_proj` | Project ray radiances onto `(4 + K)` spherical-harmonic moments and ground flux |
| `warm/sos_vprod`, `warm/sos_vprod_y` | `ksplit_producer.cu` | `sos_vprod_y`, `sos_vprod` | Ray SH basis builder and KSPLIT column-record aerosol producer |
| *(setup)* | `strato_lut.cu` | `strato_lut_build` | Builds the 16,385-node stratospheric Mie phase lookup table |
| *(fallback / KSPLIT / clocks)* | `fused_transport.cu` | `sos_fused` (general) | General/fallback transport, KSPLIT `record`/`prod`/`slim`/`slimray`, and section clocks |

## Shared headers (`common/`)

| Header | Contents |
|---|---|
| `common/config.cuh` | Dimensions (`NCOMP=5`, `FW=1|15`, `SH_L=16|24|32`, `K`, `NMOM`, `AERO_W`), `ProfilePolicy`, fastmath switches |
| `common/profiles.cuh` | `clip`, `search`, altitude support, `profile_at`, `extinction_at`, `hg`, `mie_phase`, `tropo_phase`, `kah`, `LayerMask` |
| `common/layers.cuh` | Opt-in homogeneous air shells (`-DLAYERED_AIR` only; empty otherwise) |
| `common/geometry.cuh` | `PathSegment`, `RaySegments`, bilinear `(h, chi)` stencil, rotation tensor, `RayFrame`, sample records |
| `common/harmonics.cuh` | `LM`, `ProjectionSum`, `sh_basis`, `projection_column`, `projection_cosines`, `ground_weight`, corner SH contraction |
| `common/panels.cuh` | `quadrature_node`, `SampleLane`, `EndpointProfiles`, `PanelSample`, `PairedPrefix`, `cp.async` staging, `SharedStorage` |
| `common/ground.cuh` | First-order ground-reflected phase sums (`tropo_ground_sum`, `gf_sums`, `ground_sh_sums`) |
| `common/policy.cuh` | `TransportPolicy` and ABI macros for `fused_transport.cu` and `first_light.cu` |

## Key data layouts

- **Wavelengths (`FW`)**: specialized to `1` or `15`. Fast transport pads to `FAST_WAVE_STRIDE = 16`
  (or `2` for `FW=1`); aerosol records pad to `AERO_W = 16` (`4` for `FW=1`) for `float4` stores.
- **Spherical harmonics (`SH_L`)**: `K = (SH_L + 1) * (SH_L + 2) / 2` triangular modes indexed by
  `ix(l, m) = l * (l + 1) / 2 + m`.
- **Ray radiance**: `[ray, FW, 4]` storing the four symmetric Stokes-tensor components `(xx, yy, zz, xz)`
  with total intensity `trace = xx + yy + zz`.
- **No floating-point atomics**: only integer work-queue / completion counters use atomics.

## Checking without a GPU

- Offline NVRTC compile + register/spill report:
  `python tools/check_cuda.py --arch sm_89 --resources`
- Host CPU emulation tests (compiled with `clang++` and checked against NumPy):
  `python -m pytest -q src/sosfuse2/tests/test_fast_transport.py src/sosfuse2/tests/test_projection_batches.py src/sosfuse2/tests/test_fused_host.py`
