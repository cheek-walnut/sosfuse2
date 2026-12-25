# Performance

## Where the kernels stand

If you want to make a kernel faster, start here. A 24 GB NVIDIA GPU ran the launches of
`tools/try_kernel.py` with `SOSFUSE2_DEVICE_PROFILE=split`, once for the time and once under Nsight Compute for the
counters. The counters are from the longest launch of each kernel that was measured. The state was solved at the default
order `L = 16`, so the table does not describe `L = 24` runs, and the clock during the counter run was not recorded.

| Kernel | Time in one run | FP32, % of peak | DRAM, % of peak | L1, % of peak | L2, % of peak | Active threads per warp | Registers |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sos_vprod` | 829 ms | 13 | 64 | 63 | 18 | 30 of 32 | 135 |
| `sos_fused`, first light | 760 ms | 4 | 10 | 60 | 14 | 17.5 of 32 | 128 |
| `sos_fused`, later passes | 641 ms | not measured | | | | | |
| `hg_strato_direction_table` | 241 ms | 5 | 1 | 91 | 76 | 31 of 32 | 40 |
| `sos_slim_proj` | 54 ms | not measured | | | | | |
| `fl_project` | 50 ms | 5 | 21 | 75 | 4 | 19 of 32 | 78 |
| `sos_vprod_y` | 29 ms | 1 | 67 | 75 | 96 | 9 of 32 | 36 |

- No kernel is near the FP32 limit. Peaks are 30.3 TFLOP/s and 300 GB/s, and the FP32 count takes a fused
  multiply-add as two operations. Double-precision arithmetic is negligible in all of them.
- First light leaves almost half of each warp idle and is not held back by DRAM. It looks like the kernel with the most room.
- `hg_strato_direction_table` is limited by L1, and `sos_vprod_y` by L2.
- `sos_vprod` uses the most DRAM bandwidth of the long kernels, and L1 is just as busy.

The sections below are older measurements, newest first. Kernel names and layouts have changed since some of them.

## Release 1.14.0

On GPU A (below), whole-process `run_state` wall times for `clear_89` with 45 wavelength bands on 200 km settings
(`upper_air = "us76_neff"`, `h_refine = "b2a6"`, `L = 24`, refined `χ` near the terminator, observer at 2.635 km,
`anderson_tol = 2e-4`), with warm caches:

| Refraction | 1.13.1 | 1.14.0 |
|---|---:|---:|
| off | ~73 s | ~72 s |
| on (`solar_refraction` and `observer_refraction`) | ~162 s | ~135 s |
| on / off | 2.2 | 1.9 |

Refraction-off tables are identical to 1.13.1; refraction-on tables differ by at most 4.2e-6 relative.

The wall times in this table are not directly comparable with the 1.10.0 times below. The states differ (surface albedo 0.61 for `clear_89`, 0.24 for `clear_33`, 0.05 for `clear_02`), the 1.10.0 runs used a 320 W power limit, and no power limit is recorded for the 1.13.1 and 1.14.0 runs (*Earlier GPU measurements*).

Stokes output for the same stored source on the full product grid (25 solar elevations × 18,000 sightlines × 45
bands, one `--view-file`), with a filled stratospheric attach cache (`--attach-cache DIR`):

| Option | Source preparation | Query | Write | Archive |
|---|---:|---:|---:|---:|
| default (tabulated directions, float32 `I`, `Q`, `U`) | ~6 s | ~4.5–6.5 s | 0.2 s | 243 MB |
| `--exact` | ~6 s | ~20 s | 0.2 s | 243 MB |
| `--storage quantized --compress zstd` | ~6 s | ~4.5–5 s | 0.9 s | 37 MB |

Without a filled cache, preparing the stratospheric columns took 60 s instead of 6 s for this source; `stokes`
keeps no disk attach cache unless `--attach-cache` is given, so every query without it pays this. In 1.13.1 the NumPy observer took 231 s for
5 sightlines and 743 s for 50 at the same 25 solar elevations; the full grid was not run. For comparison, the
radiance table (`I` only) of this source takes about 18 s to query.

## Release 1.10.0

On GPU A, a 10 GB NVIDIA graphics processing unit (GPU; described below), whole-process wall times with warm caches on the full `state200` production grid (`top_km = 200`, `h_refine = "b2a6"`, `nchi = 109`, Legendre degree `L = 24`, `anderson_tol = 2e-4`; see [Finer and taller grids together](MODEL.md#finer-and-taller-grids-together)) were:

| State | Stratospheric aerosol | 1.9.2 wall time | 1.10.0 wall time |
|---|---|---:|---:|
| `clear_33` | on | ~310 s | ~58–66 s |
| `clear_02` (`states_v1.json`) | off | 130–144 s | ~53 s |

The largest bundled state, `clear_80`, also completed on the 10 GB card. Warm phase 0 uses fewer passes per transport point with a centred quadratic angular B-spline lookup (ground and phase-2 table launches retain the cubic lookup), stratospheric first scattering and eligible Anderson history move to the GPU, and phase 2 accelerates table queries on the GPU via angular tables and two-sample first-scattering transport.

On the host, preparation of the next wavelength chunk overlaps the active solve, workers read shared geometry by file offset and reuse ray paths across wavelengths, and stratospheric columns prepare in parallel. The runtime C99 column-integral library agreed with its NumPy fallback within `1e-12`. See [Tested configurations](TESTED.md) for radiance comparisons.

On an Apple silicon GPU with experimental MLX, the small-grid stratospheric fixture FX-C3 dropped from ~29 s to ~6.7 s end to end (including ~0.5 s for queries in the faster run; cache state unrecorded).

## Earlier GPU measurements

GPU A, GPU B, and GPU C denote three NVIDIA GPUs spanning multiple generations, run at power limits of 180–200 W, 72 W, and 450 W in kernel probes; release timings for 1.6.1, 1.9.0, and 1.10.0 ran GPU A at 320 W (no power limit is recorded for the 1.13.1 and 1.14.0 timings). A separate survey across GPU A and two other cards supplied the cross-card scaling fit. The 1.2.0 stall probe under *Stall reasons* measured its `KSPLIT=0` (unsplit) path. Derived figures are marked *estimate*.

## Release 1.9.0 on GPU A

Two states on the 200 km settings (`L = 24`, `anderson_tol = 2e-4`, fused multiply-add contraction [`FMAD`] and fast-math [`FASTMATH`] off) were timed on GPU A via the same benchmark harness with identical power/clock settings and warm column and geometry caches:

| State | Stratosphere | 1.8.0 (s) | 1.9.0 (s) | Speedup |
|---|---|---:|---:|---:|
| `clear_02` (`states_v1.json`) | off | 1,863 | 136.8 | 13.6 |
| `clear_33` | on | 1,239.6 | 277.5 | 4.5 |

Both states matched the reference evaluation counts and convergence masks and agreed within ~`1e-6` of each solar elevation's maximum. In `clear_33`, warm phase 0 fell from 810 s to 23 s on the angular direction-table path, leaving first scattering (~126 s) and Anderson mixing as the main remaining source-solve costs.

## MLX transport on Apple silicon (1.9.0, experimental)

On an otherwise idle Apple silicon Mac (16 GB unified memory), a two-thread reduced NumPy `run_state` solve of fixture FX-N (`checks/reference_data/fixtures.json`, stratosphere disabled, aerosol optical depth [AOD] 0.02, black surface, 45 wavelengths in three chunks, 21 Anderson evaluations) ran twice with `SOSFUSE2_MLX=1` and twice without:

| Stage | MLX | NumPy |
|---|---|---|
| Whole run | 39–41 s | 79–80 s |
| Source solve | 20–21 s | 61 s |
| — transport passes | 0.1–0.2 s | 41 s |
| — observer queries (NumPy in both) | ~20 s | ~20 s |

In 1.9.0, observer queries and geometry preparation remained on the central processing unit (CPU), halving whole-run wall time; full-grid MLX measurements in 1.9.0 covered transport passes only.

## Release 1.6.1 on GPU A

Both releases ran the `clear_34` command under *Reproducing* on GPU A (`split` device profile, identical power and clock settings). Cold runs started from an empty work root and caches; warm runs repeated on the same root.

| Release | Cold runs (s) | Warm runs (s) | Split path (`ksplit_effective`) |
|---|---:|---:|---|
| 1.5.2 | 315.8, 315.3 | 219.5, 219.6 | 0, reason `state_minimum_exceeds_solo_budget` |
| 1.6.1 | 241.1, 240.7 | 156.2, 155.5 | 3, reason `fits` (24 B column records from 1.6.0) |

Release 1.6.1 ran 1.31× faster cold and 1.41× faster warm by combining 1.6.0 transport kernel changes with `KSPLIT=3` enabled by smaller records on a 10 GB card. Release 1.6.0 had stopped at chunk 2 with `E_VRAM_FREE`; 1.6.1 frees chunk temporaries between chunks.

Nsight Compute 2025.3.1 profiled the 1.6.1 command on GPU A, filtering for `vp_scatter`, `sos_vprod_y`, `sos_vprod`, and `sos_slim_proj` across the first 40 matching launches (all in iteration 1). Because replay lengthened each chunk to ~8 s, the adaptive launch planner shrank later `sos_vprod` chunks to one block; those 30 one-block launches (streaming multiprocessor [SM] utilisation 0.5 %) are excluded below. Stalls are warps per issue-active cycle (`smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio`).

| Kernel | Launches kept (grid blocks) | SM % | Memory % | Occupancy achieved / theoretical | Registers | Largest stall | Next stalls |
|---|---|---:|---:|---|---:|---|---|
| `sos_vprod` | 4 (760–12,897) | 57.7–63.1 | 64.2–70.0 | 23.2–24.7 / 25.0 | 128 | `mio_throttle` 1.09–1.19 | `not_selected` 0.73–0.79, `wait` 0.60–0.61, `long_scoreboard` 0.53–0.59 |
| `sos_vprod_y` | 3 (1,314–25,251) | 73.2–84.7 | 31.8–37.1 | 79.5–97.2 / 100 | 28 | `tex_throttle` 8.75–12.34 | `short_scoreboard` 6.08–6.64, `wait` 1.55–1.58 |
| `vp_scatter` | 3 (127–1,015) | 8.5–14.7 | 30.3–49.2 | 3.8–14.3 / 14.6 | 39 | `short_scoreboard` 4.79–20.25 | `long_scoreboard` 4.01–8.92, `wait` 2.06–2.13 |
| `sos_slim_proj` | 1 (60) | 11.7 | 11.7 | 8.3 / 33.3 | 119 | `short_scoreboard` 2.93 | `barrier` 2.01, `wait` 1.45 |
| `sos_fused` slimray | 1 (6,566) | 51.8 | 37.9 | 24.6 / 25.0 | 147 | `wait` 1.25 | `long_scoreboard` 0.90, `not_selected` 0.73 |

In `sos_vprod`, the 17 stall metrics (of 20 measured) excluding `selected` and per-pipe sub-breakdowns sum to 4.2–4.3 warps per issue-active cycle; adding the issuing warp gives the measured 5.2–5.3 warp cycles per issued instruction. As in the pre-1.1.0 probe (`mio_throttle` 0.83, L1 61 %), `sos_vprod` remains memory-pipe bound (`mio_throttle` dominant, L1 cache at 69–71 % of peak).

The final two rows come from two separate single-launch runs (skipping the first matching launch, profiling the second, then exiting), because the 40-launch capture ended before `sos_slim_proj` and because `sos_fused` shares its kernel name across first-light, record, and slimray variants. Slimray was isolated via the NVIDIA Tools Extension (NVTX) range `p2min_slimray` enabled by `SOSFUSE2_P2MIN_NVTX=1` (`ncu --nvtx --nvtx-include 'p2min_slimray/'`). Both launches occurred early in chunk 1 and represent single-launch grids only.

## How the work is laid out

A default-grid solve iterates a source field over 3,300 `(height, χ)` cells (where `χ` is angular distance from the sub-solar point) across 45 wavelengths processed in three 15-wavelength chunks (`FW=15`, also called bundles in some records). Each chunk converges independently (8, 6, and 6 evaluations for `clear_34` in 1.9.0). Integrating along 12 Gauss–Legendre directions per polar interval walks ~2.4 × 10⁸ ray samples per chunk. In the pre-1.1.0 probe, one evaluation took 1.6–1.7 s and full-grid solves took 53–57 s of GPU kernel time.

The CUDA backend centres on `sos_fused` (`src/sosfuse2/backends/kernel/fused_transport.cu` and `first_light.cu`) and `sos_fast_slim` (`src/sosfuse2/backends/kernel/fast_warm.cu`), specialised at NVIDIA Runtime Compilation (NVRTC) time alongside helper kernels. At `KSPLIT=3`, an evaluation runs:

| Kernel | Role | Thread mapping |
|---|---|---|
| `sos_fused` K_FIRST | First light: direct sunlight scattered once into every cell | One cell per block, one ray per warp |
| `sos_fused` RECORD | Walks rays once and writes per-sample column records (24 B per sample) | Same |
| `vp_scatter`, `sos_vprod_y`, `sos_vprod` | Aerosol phase-function value per sample and corner (`float4` per thread) | Plan built by CUDA UnBound (CUB) sort/scan |
| `sos_fused` slimray (`SLIM` + `SLIM_RAYS`) | Rebuilds attenuation from column records and per-sample path weights, reads four corner source rows and aerosol record, accumulates four Rayleigh tensor components and aerosol Legendre moments | Two ray steps per warp (half-warp `lane>>4`), wavelength `lane&15` (15 active lanes + 1 pad) |
| `sos_slim_proj` | Projects accumulated radiance onto the source basis | 32-ray tiles of 64 moments |

Outside `KSPLIT`, eligible warm passes use fast transport kernels around `sos_fast_slim`: the direct path evaluates phase values with `sos_vprod_y`, `vp_c0cp_chunk`, and `sos_vprod_direct` and projects with `sos_slim_proj`, whereas the angular path reads a direction table from `sh_direction_table` and projects phase 0 with `sh_project` (*Release 1.9.0 on GPU A*). First light can also read a ground table built by `hg_direction_table`.

The kernels use no floating-point atomics—only integer counters assign rays and mark finished cells—and accumulate in a fixed order in both modes. Because transport paths are chosen per launch, set `"deterministic": true` in the [run file](ENVIRONMENT.md#execution-keys) to fix the transport path for repeats on the same GPU; repeats are judged at rtol 1e-5 and output hashes are diagnostic (see [CHECKS](CHECKS.md)).

The first-light phase-0 and `FAST_FIRST` variants of `sos_fused` carry `__launch_bounds__(256, 2)`. In 1.0.x, slimray used 127 registers (128-thread blocks, 18–19 KB shared memory), yielding 4 blocks/SM (16 warps, 33 % occupancy). Adding nitrogen dioxide (NO₂) and oxygen collision-induced absorption (O₄) raised registers to 141 in the 1.2.1 probe, cutting residency to 3 blocks/SM (25 % occupancy) even though shared memory permitted 5 blocks/SM. Kernel code lives in `src/sosfuse2/backends/kernel/`, launch planning in `src/sosfuse2/solve/launch_budget.py` and `src/sosfuse2/solve/transport_launch.py`, and split transport in `src/sosfuse2/solve/ksplit.py` and `src/sosfuse2/solve/ksplit_plan.py`.

`KSPLIT=3` holds a full chunk's column records in device memory: six 32-bit floats (24 B) per sample (five constituent columns plus stratosphere), while the consumer computes the quadrature path weight on the fly and carries it in the 112 B `PointM2` layout. (For earlier memory fallbacks, see release 1.1.0.)

## Where the time goes

Nsight Compute profiled transport evaluation 2 of the pre-1.1.0 research kernel on GPU A via application replay (36 metrics, 12 passes; chunks were 0.56× production size, so launch counts differ from production; utilisations are per launch). Acronyms: 64-bit floating-point (`FP64`), load/store unit (`LSU`), dynamic random-access memory (`DRAM`), 32-bit floating-point (`FP32`), general matrix multiply (`GEMM`).

| Kernel | Profiled time share | SM % | Memory % | Issue slot % | Occupancy achieved / theoretical | Registers | FP64 pipe % | Limit at own peak |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `sos_fused` slimray | 34 % | 61.4 | 35.4 | 63.8 | 32.0 / 33.3 | 127 | 39.7 | 1.57× (issue) |
| `sos_vprod` | 34 % | 53.5 | 58.9 | 52.3 | 24.3 / 25.0 | 128 | 0 | 1.70× (L1 61 %, LSU 55 %) |
| `sos_slim_proj` | 19 % | 5.3 | 5.3 | 10.7 | 8.3 / 33.3 | 119 | 8.6 | Grid too small on GPU A (3.6 waves on GPU B) |
| `sos_fused` phase-1 ground | 7 % | 6.9 | 6.9 | 21.2 | 8.3 / 25.0 | 162 | 19.2 | 8–34 blocks on GPU A; 0.8 % of time on GPU B |
| `vp_scatter` | 4 % | 12.1 | 41.1 | 7.5 | 13.3 / 14.6 | 39 | 0 | 2.4× |
| `sos_vprod_y` | 3 % | 80.4 | 35.4 | 47.9 | 90.6 / 100 | 28 | 82.4 | 1.24× (FP64 pipe) |

Across a combined cold + warm solve (112.9 s kernel time), shares were `sos_fused` 60.6 %, `sos_vprod` 28.9 %, `sos_vprod_y` 2.7 %, Anderson FP64 GEMM 2.4 %, and `sos_slim_proj` 2.2 %.

On the roofline model, slimray achieved 15.6 % of peak FP32 throughput and 180 GB/s DRAM bandwidth (24 % of GPU A peak); its 25.8 FLOP/B arithmetic intensity sits below the 39 FLOP/B ridge point yet far beneath both roofs. `sos_vprod` sat on the memory pipe (`mio_throttle` 0.83, L1 61 %). Slimray's 39.7 % FP64 pipe activity is not explained by counted FP64 arithmetic (`DFMA`, `DADD`, `DMUL`: 6.9 × 10⁷ warp instructions vs 1.9 × 10¹⁰ SM cycles, ~280 cycles/instruction vs 16 hardware cycles; `math_pipe_throttle` 0.11), indicating uncounted FP64 conversions/comparisons (*estimate*); removing FP64 from inner geometry changed slimray time by only 0.4 %.

## Stall reasons

`Issue slot %` is the fraction of cycles in which a scheduler issued an instruction; in the remaining cycles every assigned warp was stalled. Earlier probes identified `long_scoreboard` as the largest *measured* stall; later probes quantified the previously unmeasured budget.

| Kernel stage | Occupancy | Issue active | Dominant stall | Other stalls | Local memory |
|---|---|---|---|---|---|
| First fused kernel | 16.7 % (shared memory, 1 block/SM) | — | `long_scoreboard` 52 % | FP64 pipe 2.5 %, DRAM 0.15 % | Spill 0 |
| Slimray after register work | 33.0 % (registers, 4 blocks/SM) | 57.2 % | `long_scoreboard` 2.85 warps/issue (~41 % of stalled warps) | `short_scoreboard` 0.57, `mio_throttle` 0.07 | 6.06 M local-load sectors (< 0.1 % of instructions; not spills) |
| Slimray after two steps/warp | 33.1 % (128 regs, 4 blocks/SM) | 65.8 % | `long_scoreboard` 1.36 warps/issue (largest of 4 measured) | `short_scoreboard` 0.47, `math_pipe_throttle` 0.10, `mio_throttle` 0.012; 24.8/32 active threads | Spill 0 |
| Release 1.2.1 on GPU B (`KSPLIT=3`) | 24.9 % (141 regs, 3 blocks/SM) | 52.2 % | `wait` 1.50 warps/issue | `long_scoreboard` 1.19, `not_selected` 0.62, `short_scoreboard` 0.52, `no_instruction` 0.23, `math_pipe_throttle` 0.09; 24.7/32 active threads | 18.4 M local-load sectors per 25 ms launch (141 regs; not read as spills) |

The four stalls measured after two steps/warp summed to 1.95 of an estimated 5.0 stalled warps/issue, leaving ~3 warps/issue in unmeasured categories (`wait`, `not_selected`, `branch_resolving`, `no_instruction`; *estimate*).

`long_scoreboard` measures waits on level-1 texture/data cache (`L1TEX`) loads—global loads in slimray. GPU machine assembly (`SASS`) showed `__ballot_sync` and `__syncwarp` at the end of every corner preventing load hoisting across corners, causing four or more serial L2 round trips per ray step. Hoisting the step's aerosol, source-row, and column-record loads before the corner loop (`SLIM_PRELOAD`) cut slimray time by 13 %. However, a GPU B knockout folding all step global loads into an L1-resident range (making loads effectively free at the cost of wrong values) reduced `long_scoreboard` only from 0.476 to 0.239 warps/issue and launch time from 125.6 to 122.3 ms (−2.6 %), proving slimray is not load-latency-bound (≤ 3 % headroom). Forcing 5 blocks/SM before absorbers were added (`__launch_bounds__(128, 5)`, 96 registers vs 127) gained only 0.5 % of cycles.

A release 1.2.0 probe (Nsight Compute 2025.3.1 on GPU A) ran the full-grid reference state through `KSPLIT=0` via `jobs/run_state.py` after `reference_checks --gf` refused the memory fallback (fixture captures from `reference_checks --all` used 256-thread blocks and 128 or 251 registers, so they did not sample the 127-register, 128-thread slimray variant). Timing used one pass per run; program-counter (PC) sampling aggregated 2 passes per launch on different production grids.

| Timing run | Grid blocks | Threads / block | Registers / thread | Duration | `long_scoreboard` / issue active | Local-load sectors |
|---|---:|---:|---:|---|---:|---:|
| Production | 1,894 | 128 | 255 | 1.820608 s | 1.973504 | 118,332,756 |
| Production | 648 | 128 | 255 | 0.659964 s | 1.760762 | 45,947,466 |
| Production | 2 | 128 | 251 | 0.006786 s | 1.441187 | 6,912 |
| Fixtures (4 launches) | 1 | 256 | 128 | 733.344–816.608 µs | 0.424129–0.528831 | 3,447–3,987 |
| Fixtures (4 launches) | 2 | 256 | 251 | 230.976–244.928 µs | 0.523260–0.610426 | 567–657 |

| PC sampling run | Grid blocks | Threads / block | Registers / thread | 1st category | 2nd | 3rd |
|---|---:|---:|---:|---|---|---|
| Production | 1,874 | 128 | 255 | `wait` 27.2 % | `long_scoreboard` 26.4 % | `selected` 17.4 % |
| Production | 672 | 128 | 255 | `long_scoreboard` 29.0 % | `wait` 26.2 % | `selected` 16.8 % |
| Production | 508 | 128 | 255 | `long_scoreboard` 28.7 % | `wait` 25.9 % | `selected` 16.8 % |
| Fixtures | 1 | 256 | 128 | `short_scoreboard` 32.6 % | `wait` 28.1 % | `selected` 17.2 % |
| Fixtures | 2 | 256 | 251 | `wait` 30.3 % | `short_scoreboard` 22.0 % | `selected` 20.1 % |
| Fixtures | 1 | 256 | 128 | `short_scoreboard` 32.3 % | `wait` 28.8 % | `selected` 17.2 % |
| Fixtures | 2 | 256 | 251 | `wait` 27.9 % | `short_scoreboard` 20.8 % | `selected` 20.5 % |
| Fixtures | 1 | 256 | 128 | `short_scoreboard` 32.0 % | `wait` 28.6 % | `selected` 15.9 % |
| Fixtures | 2 | 256 | 251 | `wait` 25.3 % | `short_scoreboard` 23.2 % | `selected` 19.1 % |
| Fixtures | 1 | 256 | 128 | `short_scoreboard` 30.4 % | `wait` 26.5 % | `selected` 20.1 % |
| Fixtures | 2 | 256 | 251 | `wait` 28.4 % | `selected` 22.3 % | `short_scoreboard` 18.6 % |

The first table reports stalled warps per issue-active cycle; the second reports percentages of total PC-sampling categories (including non-stall `selected`). Hitting the 255-register ceiling in `KSPLIT=0` produced 1.18 × 10⁸ local-load sectors in a 1.8 s launch (register spilling absent from 127-register slimray), with `wait` and `long_scoreboard` each ~25 % and `selected` ~17 %. The top `SASS` `long_scoreboard` site (`FMUL.FTZ R129, R128, R132`, 187,608 samples: 18.1 % of `long_scoreboard`, 5.11 % of all PC samples) reflects wait attribution to the load-consuming instruction.

On GPU B (installed release 1.2.1, `KSPLIT=3`, separate one-pass stall-metric runs and one PC-sampling run), slimray launched 77k–81k 128-thread blocks with 18.4 KB dynamic shared memory; 141 registers limited residency to 3 blocks/SM (24.9 % occupancy, 52.2 % issue activity, 24.7/32 active threads). Nine measured stalls—including `lg_throttle` 0.03, `mio_throttle` 0.02, and `barrier` 0—summed to 4.20 warps/issue against 4.73 estimated (89 % explained, with `long_scoreboard` from the earlier pass; 18.4 M local-load sectors per 25 ms launch at 141 registers are not read as spills). PC sampling gave `wait` 26.6 %, `long_scoreboard` 21.0 %, `selected` 17.7 %, `not_selected` 10.6 %, `short_scoreboard` 9.3 %, `branch_resolving` 7.2 %, `dispatch_stall` 3.1 %, and `tex_throttle` 2.0 % (top `long_scoreboard` instruction: a load-consuming `FFMA`). Fixed-latency `wait` dominates because 3 warps/scheduler at 25 % occupancy cannot fully hide pipeline latency; recovering the fourth block via `__launch_bounds__` remains an untested candidate.

## Headroom

In the pre-1.1.0 profile, `sos_fused` slimray, `sos_vprod`, `sos_slim_proj`, `vp_scatter`, and `sos_vprod_y` accounted for 88.7 % of evaluation GPU time. Pushing each to its own limiting unit would speed evaluation kernel time by 1.72× (*estimate*). The last column of *Where the time goes* gives such a limit for four of the five kernels but not for `sos_slim_proj` (nor for the phase-1 ground kernel, which is outside the 88.7 %). Applying the four given limits to the table's time shares (scaled so that the five kernels make up 88.7 %), with `sos_slim_proj` and the remaining 11.3 % unchanged, gives 1.38×; 1.72× corresponds to a limit of about 4.9× for `sos_slim_proj`. With host gaps taking 21 % of wall time, kernel-time speedups of 1.38× and 1.72× give wall-time speedups of 1.28× and 1.49×, or 1.75× and 2.18× with zero gaps (*estimate*). Across cards, state kernel time scaled as `t ∝ (SM count × clock)^−0.67` (~1.6× for 2× SMs at equal clock), though this two-parameter fit over three anchor cards mixes power regimes, `KSPLIT` paths, and small-grid tails and is only indicative.

With two overlapped states, the pre-1.1.0 research kernel averaged 76 s wall time per full state (25 solar elevations, 100 × 180 directions, 45 bands). That is wall time per state, a different quantity from the 53–57 s of GPU kernel time per full-grid solve under *How the work is laid out*. Remaining speedup headroom was estimated then at 1.4–1.7×.

## What was tried

*Kept?* records the verdict in the measured build; release 1.9.0 subsequently replaced double-single and FP64 paths with FP32 device geometry/spherical harmonics and compensated FP32 projection sums. Across pre-1.1.0 builds, GPU time for `reference_checks --gf` (one cold + one warm full-grid solve) dropped from 151.0 to 106.9 s (−29 %, 53.5 s/solve), cutting per-state time by 26 % in a separate run.

| Change | Result | Kept? |
|---|---|---|
| **Wavefront streaming consumer (`SLIM_STREAM`).** Un-fused slimray into a sample-materialisation geometry pass (thread = sample) and a communication-free consumer (thread = ray × wavelength lane). | Micro-benchmark showed 3.3–5.4× per sample vs 6.49 ns/sample, but production runs degraded: GPU C 0.55 → 1.00 ns/sample (+23 % wall time), GPU B 2.44 → 2.84 ns (+8.6 %), GPU A 2.21 → 1.94 ns (+0–10 % wall time). **Baseline had been overstated 1.9–2.9×** (dividing whole-state time by one chunk's samples and misreading event-synchronised production timers as asynchronous). Streaming moves ~508 B/sample through DRAM vs ~276 B fused (*estimate*), so it cannot win even with zero launch gaps. | Reverted |
| Two ray steps/warp in slimray (half-warps) | Slimray −29 % (static prediction −37 %); issue active 77.7 → 65.8 % with unmeasured stalls remaining | Kept |
| Pre-loop load hoisting (`SLIM_PRELOAD`) | Slimray 41.5 → 36.0 s (−13 %), registers 107 → 117, spill 0 | Kept |
| Global-load L1 address-folding knockout (GPU B) | `long_scoreboard` 0.476 → 0.239 warps/issue, launch time −2.6 % (≤ 3 % latency headroom; not latency-bound) | Measurement |
| Next ground-direction prefetch (`GROUND_PREFETCH`) + 16-slot reduce-scatter (`TRANSPORT_RS2`) | Instructions −15 %, time −9 to −17 %; 32-slot variant spilled 64 → 144 B and was dropped | Kept |
| Register-resident ray constants + 128-bit record reads (`WARM_LANE`) | Step-loop LSU instructions 92 → 41 (−55 %), slimray −4.3 % for first −27 % (LSU not the limiter) | Kept |
| Double-single point geometry (`PATH_DS`, first light, `vprod_y`) | First light −17 to −22 %, RECORD −38 %, `sos_vprod_y` 11.6 → 2.6 s; **slimray unchanged (−0.4 %)** despite 39 % FP64 pipe activity | Kept; replaced by FP32 in 1.9.0 |
| 32-ray tile projection (`sos_slim_proj`, `fl_project`) | `sos_slim_proj` 14.0 → 2.4 s (−83 %), `fl_project` 5.1 → 1.6 s, GPU total −7.5 % | Kept |
| Global instead of shared FP64 accumulators (`ACC_GLOBAL`) | Occupancy 16.7 → 24.5 %, instructions per cycle (IPC) 0.58 → 0.81, first light −22 % | Kept; retired in 1.9.0 |
| `__launch_bounds__(128, 5)` on slimray (96 registers) | −0.5 % of cycles | Rejected |
| 3 blocks/SM on ground batch (`GROUND_BATCH_SHFL` + bounds) | Slower | Rejected |
| Coefficient-sorted plan, non-scattering `vp_scatter`, double-single `sos_vprod_y` | Output unchanged; `sos_vprod` shared-memory limit (30 KB, 3 blocks/SM) remains | Kept; double-single replaced in 1.9.0 |
| Host: repeated per-launch pinned allocation (~11 s/state) | Removed | Fixed |
| Host: plan-kernel issue gaps (pre-1.1.0 plan rebuild: 12,612 small launches/eval; gaps were 73 % of a 21 % host gap) | With the plan stored, a run on another GPU issued 828 launches/eval and gaps of that class were 1.3 %; CUDA graphs / persistent kernels unnecessary | Not pursued |
| Host: recomputing stratospheric attach geometry per chunk (23.6–29.1 s; client CPU 103 s > GPU 55 s; GPU B utilisation 66 %) | Attach cache + process memo: 15.7 → 1.1 s/chunk on GPU A (GPU B utilisation not re-measured) | Fixed |
| Apple silicon port (MLX) | Experimental subset backend since 1.9.0 (`docs/ENVIRONMENT.md`) | Experimental |

Two profiling pitfalls affect these numbers: (1) on power-capped GPUs, raising IPC lowers boost clocks and can lengthen untouched kernels by 1–2 s, so changes are judged by total state GPU time alongside clock speed; (2) under Nsight Compute, the 10–20 GB persistent resident state breaks multi-pass kernel replay on save/restore, requiring either single-pass isolated runs (`-k regex:^sos_fused$ --launch-skip N --launch-count 1`) or application replay.

## Power and clocks

In one pre-1.1.0 run, median SM clock dropped to 1,185–1,260 MHz against a 2,040 MHz maximum (throttled on 69 % of samples); another ranged across 1,440–1,710 MHz by kernel mix. Uncapped slimray reached 0.55 ns/sample. Because power capping trades higher IPC for lower clocks, the table above reports whole-state GPU totals.

## Reproducing

Prepare O₄ in the asset cache per the [quick start](../README.md#quick-start), then run:

```sh
python -B -m sosfuse2.jobs.run_state --id clear_34 --backend cupy --work-root ./work
```

Any state ID in `assets/states_v2.json` works identically. The `clear_02` rows of the 1.9.0 and 1.10.0 tables belong to `assets/states_v1.json` (stratospheric layer `unsupported`, so none is computed unless `--stratosphere on`), which the default `--states` file names as its parent, so `--id clear_02` needs no extra option. Those rows ran the 200 km settings of [Finer and taller grids together](MODEL.md#finer-and-taller-grids-together), with the three density options that an extended top needs (`--id clear_33` gives the stratospheric rows):

```sh
python -B -m sosfuse2.jobs.run_state --id clear_02 --settings-json settings.json --density-profile usstd76 \
  --ozone-profile usstd76 --rayleigh-column usstd --backend cupy --work-root ./work
```

This reproduces the state and the grid (71 height nodes, 109 `χ` nodes), not the benchmark harness, the power limit or the kernel environment variables of the tables, which report warm runs. The GPU name selects the device profile automatically; add `--device-profile split` to force the profiled configuration on another card (launch environment variables still override it).

`work/out/<id>/meta.json` records `elapsed_seconds`, `source_seconds`, `query_seconds`, and `kernel.launch.by_kind` (launch counts and CUDA-event GPU seconds per launch kind in the last chunk whenever the profile sets a launch time limit—true for both default CUDA profiles—or adapts launch size). Tier 2 of `docs/CHECKS.md` runs the same kernels on reduced fixtures. For profiling, wrap the command in `nsys` for timelines and `ncu --target-processes all` (one metric group per run). Check `ksplit_effective` and `ksplit` in `meta.json` for active path, reason, and memory estimates; see [Device memory diagnostics](ENVIRONMENT.md#device-memory-diagnostics) for fallback warnings and CuPy pool tracing.

## The open question

Slimray walks spherical-shell rays with 15 wavelengths across a half-warp and two steps per warp, reading column records, path weights, four corner source rows, and one aerosol record per sample. In the 1.2.1 probe (141 registers, 25 % occupancy, 52 % issue active, 24.7/32 active lanes), fixed-latency `wait` led `long_scoreboard`. Slimray is bound by neither DRAM, FP32 throughput, nor load latency (`SLIM_PRELOAD` gained 13 %, and the L1 knockout bounded remaining load-latency headroom at ~3 %, ruling out ray interleaving and lane-cooperative loads). Recovering the fourth block/SM lost in 1.1.0 remains the only cheap untested experiment.

Static instruction counts total ~660 warp instructions per ray step (570 across four corners in `corner_tensor`, 91 for attenuation) versus a hand-counted arithmetic floor of ~250 (47 × 4 + 62; *estimate*). The overhead stems from four `logf` calls per corner, precise-division slow paths, warp coordination (`__shfl_sync`, `__ballot_sync`, `__syncwarp`), and 15-of-16 lane padding. Streaming removed lane communication (3.3–5.4× in the flawed micro-benchmark) but doubled DRAM traffic and lost in production.

Can a ray-walking × 15-wavelength layout cut lane communication and transcendental calls—lowering instructions per sample—without incurring streaming's DRAM traffic? Issues sketching a design are welcome.
