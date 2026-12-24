# Tested configurations

This record lists release verification runs by platform, Python version, and backend. See [Checks](CHECKS.md) for commands and tolerances of `reference_checks --all`, `--stage`, and `--gf`, named `gate` before 1.17.0. `H` and `PS` denote `G-H` and `G-PS`, `rtol` denotes relative tolerance, and persistent-queue tests and continuous integration (CI) default to `PERSISTENT_TEST_DEADLINE=2400` (2400 s).

## Release 1.20.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Source-tree pytest | Full suite, macOS arm64, Python 3.12, fresh caches | 2,606 passed, 180 skipped, 0 failed. Two of the skips need a prepared O₄ asset; both tests passed in a separate run with it. | Candidate source. |
| MLX tests | `test_mlx_*`, Apple silicon, MLX 0.33.0 | 72 passed, 0 failed. | Release source. |
| MLX comparison | `tools/mlx/compare_fx_n.py` vs the archived NumPy run (`rtol = 1e-3`) | Maximum relative radiance difference `6.2e-6` with MLX and 0 with NumPy. | Candidate source and tools. |
| Installed-package pytest, CUDA | Full suite on CUDA, Linux x86_64, Python 3.12, `PERSISTENT_TEST_BACKEND=cupy`, `SOSFUSE2_OPTION_SMOKE_SLOW=1`; files that mention CUDA, CuPy or the persistent queue in one process, the others beside it on five workers | 2,441 passed, 336 skipped, 9 expected failures (the grazing cases of [Known failures](KNOWN_FAILURES.md)), 0 failed. Skips need MLX, research inputs, source-checkout tools or `clang++`. | Candidate wheel. |
| CUDA regression | `reference_checks --all` | Passed, including G-T, G-H, and G-PS. | Wheel before the version change. |
| Full-grid CUDA comparison | `reference_checks --gf` vs fixed radiance table (`rtol = 1e-3`), worker counts from a run file | Maximum relative difference `7.944e-6`, as for 1.19.0; 8, 7, and 7 source evaluations across the three chunks. | Candidate wheel. Identical cold and warm radiance. |
| Persistent queue | `clear_33` and `clear_34` through `plan_queue` and a run file, vs the queue tables of 1.19.0 | Identical radiance for both states; 144 s from empty caches. | Wheel before the version change. |
| Refraction | `clear_34` with `solar_refraction` and `observer_refraction`, `L = 24`, 200 km, all from one run file, vs the 1.19.0 table | Identical radiance; 274 s from empty caches. | Wheel before the version change. |
| Offline CUDA compilation | Not rerun | The CUDA sources are those of 1.19.0. | |
| IPRT cases E1 and E2 | Not rerun | The last run is the one listed under release 1.16.0. | 1.16.0 release wheel and tools. |

The candidate is the commit `06c59a4`. After it, only type annotations and the form of one constructor call changed, in `foundation/run_file.py`.

## Release 1.19.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in one random order, macOS arm64, Python 3.14, fresh caches | 2,521 passed, 215 skipped, 0 failed. | Candidate wheel. |
| MLX tests | `test_mlx_*`, Apple silicon, MLX 0.33.0 | 72 passed, 0 failed. | Candidate wheel. |
| MLX comparison | `tools/mlx/compare_fx_n.py` vs the archived NumPy run (`rtol = 1e-3`) | Maximum relative radiance difference `6.2e-6` with MLX and 0 with NumPy. | Candidate wheel and tools. |
| Installed-package pytest, CUDA | Full suite on CUDA, Linux x86_64, Python 3.12, `PERSISTENT_TEST_BACKEND=cupy`, `SOSFUSE2_OPTION_SMOKE_SLOW=1` | 2,391 passed, 336 skipped, 9 expected failures (the grazing cases of [Known failures](KNOWN_FAILURES.md)), 0 failed. Skips need MLX, research inputs, source-checkout tools or `clang++`. | Candidate wheel. |
| CUDA regression | `reference_checks --all` | Passed, including G-T, G-H, and G-PS. | Candidate wheel. |
| Full-grid CUDA comparison | `reference_checks --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`, as for 1.18.1; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Comparison with 1.18.1 | `clear_34`, full grid, both on one GPU, cold and warm | Identical radiance. | Candidate wheel. |
| Persistent queue | `pipeline --persistent --ids clear_33,clear_34 --workers 2`, both | Identical tables for both states; the queue's `clear_34` equals the `run_state` table. The queues took 142 s (1.18.1) and 143 s. | Candidate wheel. |
| Refraction | `clear_34` with `solar_refraction` and `observer_refraction`, `L = 24`, 200 km, both | Identical radiance; 270 s from empty caches (1.18.1: 279 s). | Candidate wheel. |
| README full-grid command | `python -m sosfuse2 run_state --id clear_34 --backend cupy` on a 10 GB GPU, cold then warm twice | Cold 119 s, including compilation (1.18.1: 114 s). Warm 72 s and 80 s; 1.18.1 took 77 s and 77 s in alternating order. | Candidate wheel. |
| Polarized aerosols | Seven NumPy and CUDA comparisons on a 24 GB GPU (`rtol = 1e-3`) | Passed; maximum relative difference `5.4e-5`. | Source at `46e1c94`; the numerical code is unchanged since. |
| Offline CUDA compilation | `tools/check_cuda.py --arch sm_86 --resources` | 29 of 29 programs compiled; one entry point spills 4 bytes. | Candidate source. |
| IPRT cases E1 and E2 | Not rerun | The last run is the one listed under release 1.16.0. | 1.16.0 release wheel and tools. |

## Release 1.18.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Source-tree pytest | Full suite, macOS arm64, Python 3.14 | 2,251 passed, 176 skipped, 0 failed. | Candidate source. |
| Installed-package pytest, CUDA | Full suite on CUDA, Linux x86_64, Python 3.12, `PERSISTENT_TEST_BACKEND=cupy`, `SOSFUSE2_OPTION_SMOKE_SLOW=1` | 2,101 passed, 317 skipped, 9 expected failures (the grazing cases of [Known failures](KNOWN_FAILURES.md)), 0 failed. Skips need MLX, research inputs, source-checkout tools or `clang++`. | Candidate wheel. |
| CUDA regression | `reference_checks --all` | Passed, including G-T, G-H, and G-PS. | Candidate wheel. |
| Full-grid CUDA comparison | `reference_checks --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`, as for 1.18.0. | Identical cold and warm radiance and source arrays. |
| Comparison with 1.18.0 | `clear_34`, full grid, both on one GPU, cold and warm | Identical radiance. | Candidate wheel. |
| Persistent queue | `pipeline --persistent --ids clear_33,clear_34 --workers 2`, both | Identical tables for both states; the queue's `clear_34` equals the `run_state` table. The queues took 156 s (1.18.0) and 160 s. | Candidate wheel. |
| README full-grid command | `python -m sosfuse2 run_state --id clear_34 --backend cupy` on a 10 GB GPU, cold then warm twice | Cold 171 s, including compilation for the new cache keys (1.18.0: 121 s). Warm 83 s and 79 s; 1.18.0 took 86 s and 79 s in alternating order. | Candidate wheel. |
| Offline CUDA compilation | `tools/check_cuda.py --arch sm_86 --resources` | 25 of 25 programs compiled; one of 143 entry points spills 4 bytes. | Candidate source. |
| IPRT cases E1 and E2 | Not rerun | The last run is the one listed under release 1.16.0. | 1.16.0 release wheel and tools. |

## Release 1.18.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in two random orders, macOS arm64, Python 3.14, fresh caches, without the persistent-queue tests | Passed. | Candidate wheel. |
| Installed-package pytest, CUDA | Full suite on CUDA, Linux x86_64, Python 3.12, `PERSISTENT_TEST_BACKEND=cupy`, `SOSFUSE2_OPTION_SMOKE_SLOW=1` | 2,171 passed, 334 skipped, 9 expected failures (the grazing cases of [Known failures](KNOWN_FAILURES.md)), 0 failed. Skips need MLX, research inputs, source-checkout tools or `clang++`. | Candidate wheel. |
| CUDA regression | `reference_checks --all` | Passed, including G-T, G-H, and G-PS. | Candidate wheel. |
| Full-grid CUDA comparison | `reference_checks --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Comparison with 1.17.0 | `clear_34`, full grid, both releases on one GPU, cold and warm | Identical radiance. | Candidate wheel. |
| Persistent queue | `pipeline --persistent --ids clear_33,clear_34 --workers 2`, both releases | Identical tables for both states; the queue's `clear_34` equals the `run_state` table. Both queues took 154 s. | Candidate wheel. |
| README full-grid command | `python -m sosfuse2 run_state --id clear_34 --backend cupy` on a 10 GB GPU, cold then warm twice | Cold 167 s, including compilation for the new cache keys (1.17.0: 126 s). Warm 89 s and 83 s; 1.17.0 took 81 s and 91 s in alternating order. | Candidate wheel. |
| Offline CUDA compilation | `tools/check_cuda.py --arch sm_86 --resources` | 25 of 25 programs compiled; one of 143 entry points spills 4 bytes. | Candidate source. |
| IPRT cases E1 and E2 | Not rerun | The last run is the one listed under release 1.16.0. | 1.16.0 release wheel and tools. |

## Release 1.17.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite, macOS arm64, Python 3.14, fresh caches | 2,000 passed, 215 skipped, 0 failed. | 1.17.0 release wheel. |
| CUDA regression | `reference_checks --all` | Passed, including G-T, G-H, and G-PS. | Candidate wheel. The release also changes the version number, two error texts and one unused import. |
| Full-grid CUDA comparison | `reference_checks --gf` procedure vs a table of the same state solved by 1.10.6 on the same GPU (`rtol = 1e-3`) | Identical radiance; 8, 7, and 7 source evaluations across the three chunks. | Candidate wheel; identical cold and warm radiance and source arrays. The fixed reference table was not used, so its digest was not checked. |
| Comparison with 1.16.1 | The G-F state and `clear_34`, full grid, both releases on one GPU | Identical radiance. | Candidate wheel. |
| CUDA source layout | 1.16.1 source against the joined parts, 159 compile requests covering every entry point | Equal register and memory use per entry point. NVRTC alternates between two encodings of `sos_fast_slim`, also when the 1.16.1 source is compiled twice; all other code is identical. | Candidate source. |
| CUDA tests | `test_solar_refraction`, `test_review_followups`, `test_layered_default`, `test_layered_observer`, `test_stokes`, `test_direct_table_horizon`, `test_view_path_horizon`, `test_launch_split`, `test_grid_rules`, `test_projection_batches`, `test_sh_footprint`, `test_upper_air`, `test_option_combinations`, `test_C_registers` on CUDA, Linux x86_64 | 199 passed, 34 skipped, 9 expected failures (the grazing cases of [Known failures](KNOWN_FAILURES.md)). | Candidate wheel; `SOSFUSE2_OPTION_SMOKE_SLOW=1`. |
| README full-grid command | `python -m sosfuse2 run_state --backend cupy` for `clear_34` on a 10 GB GPU, cold then warm | Completed in 153 s and 85 s; 1.16.1 took 156 s and 84 s. Identical tables. | Candidate wheel. |
| IPRT cases E1 and E2 | Not rerun | The last run is the one listed under release 1.16.0. | 1.16.0 release wheel and tools. |

## Release 1.16.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in one random order, macOS arm64, Python 3.14, fresh caches | 1,913 passed, 213 skipped, 0 failed. | 1.16.1 candidate wheel; the release changes the help text of four commands, and the test files of those commands pass with it. |
| Installed-package pytest, Linux | Full suite in one random order, Linux x86_64, Python 3.12, fresh caches | 1,824 passed, 302 skipped, 0 failed. | 1.16.1 candidate wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.16.1 candidate wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Grazing solar rays on CUDA | `tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy` on CUDA, Linux x86_64 | 22 passed, 9 expected failures (strict), 0 unexpected passes. | 1.16.1 candidate wheel; the cases of [Known failures](KNOWN_FAILURES.md). |
| CUDA tests of the changed paths | `test_solar_refraction`, `test_review_followups`, `test_layered_default`, `test_layered_observer`, `test_stokes`, `test_direct_table_horizon`, `test_view_path_horizon`, `test_launch_split`, `test_grid_rules` on CUDA, Linux x86_64 | 161 passed, 30 skipped, 9 expected failures (the grazing cases above). | 1.16.1 candidate wheel. |
| README full-grid command | `python -m sosfuse2 run_state --backend cupy --work-root ./work-cuda` on a 10 GB GPU, cold then warm | Both completed (179 s and 92 s); identical tables. | 1.16.1 candidate wheel. |
| IPRT cases E1 and E2 | Not rerun | Of the files that enter a cache key, only `outputs/radiance_table.py` changed (the observer-query host cache); the solver, density and kernel code is that of 1.16.0, so the IPRT rows of release 1.16.0 apply. | 1.16.0 release wheel and tools. |

## Release 1.16.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in one random order, macOS arm64, Python 3.14, fresh caches | 1,886 passed, 213 skipped, 0 failed. | 1.16.0 release wheel. |
| Installed-package pytest, Python 3.12 | Full suite in one random order, macOS arm64, Python 3.12, fresh caches | 1,886 passed, 213 skipped, 0 failed. | 1.16.0 release wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.16.0 release wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Grazing solar rays on CUDA | `tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy` on CUDA, Linux x86_64 | 22 passed, 9 expected failures (strict), 0 unexpected passes. | 1.16.0 release wheel; the cases of [Known failures](KNOWN_FAILURES.md). |
| CUDA tests of the changed paths | `test_solar_refraction`, `test_review_followups`, `test_layered_default`, `test_layered_observer`, `test_stokes`, `test_direct_table_horizon`, `test_view_path_horizon`, `test_launch_split`, `test_grid_rules` on CUDA, Linux x86_64 | 160 passed, 30 skipped, 9 expected failures (the grazing cases above). | 1.16.0 release wheel. |
| Refraction off and on | `clear_89`, 45 bands, 200 km settings of [Performance](PERFORMANCE.md#release-1140), two runs each, vs 1.15.0 | Identical tables with refraction off and on. | 1.16.0 release wheel. |
| README full-grid command | `python -m sosfuse2 run_state --backend cupy --work-root ./work-cuda` on a 10 GB GPU, cold then warm | Both completed (156 s and 90 s); identical tables. | 1.16.0 release wheel. |
| IPRT cases E1 and E2 | The `tools/iprt_e1/README.md` commands on CUDA, Linux x86_64: `run` for E1 and E2, then `judge` against SMART-G (E1, E2), the MC files (E2 93° and 96°, E1 96° Q, U) and SMART-G with the E1 polarization MC | All six judges pass; E2 SZA 80° is reported under `undecided_angles`. Every `engine<SZA>.npz` and `stokes<SZA>.npz` array equals the run behind Tables 9b and 9c of [Validation](VALIDATION.md), and every score equals the published one. | 1.16.0 release wheel and tools. |

## Release 1.15.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in one random order, macOS arm64, Python 3.14, fresh caches | 1,872 passed, 192 skipped, 0 failed. | 1.15.0 release wheel. |
| Installed-package pytest, Python 3.12 | Full suite in one random order, macOS arm64, Python 3.12, fresh caches | 1,867 passed, 192 skipped, 1 failed: a new service-stop test called `os.waitid`, which Python on macOS has only from 3.13; the test now waits for the exited process with `ps` there, and its file passes on Python 3.12 and 3.14. | 1.15.0 candidate wheel; the release has the changed test. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.15.0 candidate wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Grazing solar rays on CUDA | `tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy` on CUDA, Linux x86_64 | 21 passed, 9 expected failures (strict), 0 unexpected passes. | 1.15.0 candidate wheel; the 30 cases of [Known failures](KNOWN_FAILURES.md). |
| CUDA tests of the changed paths | `test_solar_refraction`, `test_review_followups`, `test_layered_default`, `test_layered_observer`, `test_stokes`, `test_direct_table_horizon`, `test_view_path_horizon`, `test_launch_split` on CUDA, Linux x86_64 | 133 passed, 13 skipped, 9 expected failures (the grazing cases above). | 1.15.0 candidate wheel. |
| Refraction off and on | `clear_89`, 45 bands, 200 km settings of [Performance](PERFORMANCE.md#release-1140), two runs each, vs 1.14.0 (the package code of 1.14.1) | Refraction off: identical tables. Refraction on: maximum relative difference `3.56e-3`, from the refraction change near the local horizontal. | 1.15.0 candidate wheel. |
| README full-grid command | `python -m sosfuse2 run_state --backend cupy --work-root ./work-cuda` on a 10 GB GPU, cold then warm | Both completed (132 s and 92 s); identical tables. | 1.15.0 candidate wheel. |

The CUDA rows ran the candidate wheel; the release then changed only the V1 record write, the Stokes output check, the V1 checks of one-sided entries and of a measurement folder at the file system root, documentation and tests, none of which the CUDA rows run.

## Release 1.14.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in file order and two random orders, macOS arm64, Python 3.14 | 1,723 passed, 158 skipped, 0 failed in each order. | 1.14.1 candidate wheel. |
| Table 23 data | Table 23 and the values quoted in its section of [Validation](VALIDATION.md#log-blended-against-linear-source-interpolation-1141) recomputed from `docs/validation/interp_rule_grid_556nm.csv` | Identical to the published values. | Data file and documentation. |
| CUDA checks | Not rerun | The package code is that of 1.14.0 apart from the version string, which is recorded in run metadata and enters no cache or check identity. The CUDA rows of release 1.14.0 apply. | 1.14.0 wheel. |

## Release 1.14.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Installed-package pytest | Full suite in file order, macOS arm64, Python 3.12, fresh caches | 1,721 passed, 160 skipped, 0 failed. | 1.14.0 candidate wheel; the release adds one exception type to the table command's source pre-read (next row). |
| Installed-package pytest, changed paths | `test_stokes`, `test_identity_runner`, `test_review_followups`, `test_asset_identity`, `test_extended_top`, macOS arm64, Python 3.12 | 141 passed, 4 skipped. | 1.14.0 release wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.14.0 wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| CUDA tests of the changed paths | `test_solar_refraction`, `test_review_followups`, `test_layered_default`, `test_stokes` on CUDA, Linux x86_64 | 83 passed, 9 skipped, 1 expected failure (grazing solar rays, `docs/KERNEL.md`). | 1.14.0 wheel. |
| Refraction off and on | `clear_89`, 45 bands, 200 km settings of [Performance](PERFORMANCE.md#release-1140), two runs each, vs 1.13.1 | Refraction off: identical tables. Refraction on: maximum relative difference `4.18e-6`. | 1.14.0 wheel. |
| Stokes on CUDA | Same source, 25 solar elevations × 18,000 sightlines × 45 bands, default, `--exact` and `--storage quantized --compress zstd`, read with `load_stokes` | Default (tabulated) against `--exact`: maximum `I`, `Q`, `U` difference 1.6e-6 of the peak `I`, DoLP difference 2.2e-6. Quantized against lossless: `I` relative error 6.8e-5, `Q/I` and `U/I` error 1.54e-5. | 1.14.0 wheel. |
| README Stokes example | Reduced NumPy run, `stokes` command and `load_stokes` snippet as written, macOS arm64, Python 3.12 | Completed; `I`, `Q`, `U`, `DoLP`, `AoLP_deg` of shape (2, 2, 1). | 1.14.0 wheel. |
| README full-grid command | `python -m sosfuse2 run_state --backend cupy --work-root ./work-cuda` on a 10 GB GPU, cold then warm | Both completed (130 s and 73 s); identical tables. | 1.14.0 wheel. |

## Release 1.13.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate source tree, macOS arm64, Python 3.14 | 1,728 passed, 143 skipped, 0 failed. | Released code; one test changed afterwards (next row). |
| Installed-package pytest | All tests except names matching `persistent` or `r17`, in file order and two random orders, macOS arm64, Python 3.14 | 1,700 passed, 156 skipped, 1 failed in each order: `test_old_staged_error_is_recorded` reached the source-checkout refusal before the check it tests. The test now stands in for a checkout; with it, `test_identity_gate.py` and `test_gate.py` pass from the wheel (78 passed, 3 skipped). | 1.13.1 wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.13.1 candidate. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| CUDA tests of the new paths | `test_solar_refraction`, `test_layered_default`, `test_upper_air`, `test_option_combinations` on CUDA, Linux x86_64 | 101 passed, 4 skipped (3 need `clang++`, 1 slow case), 1 expected failure (grazing solar rays, `docs/KERNEL.md`). | 1.13.1 candidate, including `test_cuda_e1_near_solar_axis_transmission`. |
| IPRT case E1, default solver | `tools/iprt_e1/e1_default.py run` with `default_settings.json` on CUDA | `engine93.npz` and `engine96.npz` byte-identical to the scored run of [Validation](VALIDATION.md#default-solver-with-homogeneous-shells-1130). | Solver code of 1.13.1, including the layered first-order launch cap. |
| IPRT case E1, SZA 96° scoring | `e1_default.py judge --reference tools/iprt_e1/mc_sza96.csv` on the 1.13.0 engine output | +0.0239 / 0.2959 / 0.4096 / 0.1155 %, χ² 351.41 on 324 degrees of freedom; same values as the registered scoring. | Distributed judge and MC reference. |

## Release 1.13.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate source tree, macOS arm64, Python 3.14 | 1,713 passed, 142 skipped, 0 failed. | Released code apart from one test tolerance (below). |
| Installed-package pytest | All tests except names matching `persistent` or `r17`, in file order and two random orders, macOS arm64, Python 3.14 | 1,690 passed, 151 skipped in each order. | 1.13.0 wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.13.0 candidate. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| CUDA tests of the new paths | `test_solar_refraction`, `test_layered_default`, `test_upper_air`, `test_option_combinations` on CUDA, Linux x86_64 | 98 passed, 4 skipped (3 need `clang++`, 1 slow case), 1 expected failure (grazing solar rays, `docs/KERNEL.md`), 1 failed: a NumPy refraction value differed from its stored value by 1.29e-6 relative against `rtol = 1e-6`; the tolerance is now the repeat tolerance `1e-5`. | 1.13.0 candidate. |
| IPRT case E1, default solver | `tools/iprt_e1/e1_default.py run` with `default_settings.json` on CUDA | Output files byte-identical to the scored run of [Validation](VALIDATION.md#default-solver-with-homogeneous-shells-1130). | Solver code of 1.13.0; later changes touched tests, documentation and refusals. |

## Release 1.12.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate source tree, macOS arm64, Python 3.14 | 1,647 passed, 134 skipped, 0 failed. | Released code. |
| Installed-package pytest | All tests except names matching `persistent` or `r17`, in file order and one random order, macOS arm64, Python 3.14 | 1,624 passed, 143 skipped in each order. | 1.12.1 wheel. |
| Installed-package pytest | Same selection and orders, Linux x86_64, Python 3.12, NumPy backend | 1,540 passed, 227 skipped in each order. | 1.12.1 wheel. |
| Night-sky package | `tests/test_nightsky.py`, including a datetime whose `tzinfo` gives no UTC offset | 32 passed. | CPU; independent of solver. |

The CUDA checks of 1.12.0 (`gate --all`, `gate --gf` and the standalone `clear_34` reproduction) were not repeated:
solver, transport and table code are unchanged from 1.12.0 apart from the version string. See
[1.12.0](#release-1120).

## Release 1.12.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate source tree | 1,635 passed, 134 skipped, 0 failed. | Released code (later edits touched documentation only). |
| Installed-package pytest | All tests except names matching `persistent` or `r17`, in file order and one random order | 1,612 passed, 143 skipped in each order. | 1.12.0 wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.12.0 wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| Standalone CUDA reproduction | README `run_state` for `clear_34`, cold (empty work root) and warm | Both completed: 8, 6, and 6 source evaluations across the three chunks, 2,409 kernel launches each. All radiance values equal 1.11.1. | Whole-table comparison to prior release. |
| Night-sky package | `tests/test_nightsky.py`; Paranal Airglow Line And Continuum Emission (PALACE) airglow example spectrum; Table 17 of Leinert et al. (1998) | 20 passed. Annual night-mean zenith airglow agrees with the example within ~0.3 % across five intervals (360–750 nm) and 0.1 % in luminance; all 182 zodiacal values match Table 17. | Central processing unit (CPU); independent of solver. |

Full-grid and `clear_34` run records matched 1.11.1 in source evaluations, history storage, split-transport (`KSPLIT`) decision, planned graphics processing unit (GPU) memory, and `clear_34` launch counts. Because solver and table code match 1.11.1 (changes under `src/sosfuse2` outside `nightsky` and tests are limited to the version string, three file-registry rows, and the new asset entry), the 120 km atmosphere and extra CUDA checks were not repeated; see [1.11.1](#release-1111), and see [1.10.6](#release-1106) for repeated default vs deterministic CUDA runs.

## Release 1.11.1

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate source tree | 1,614 passed, 134 skipped, 0 failed. | Released code (later edits touched documentation only). |
| Installed-package pytest | All tests except names matching `persistent` or `r17`, in file order and one random order | 1,591 passed, 143 skipped in each order. | 1.11.1 wheel. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.11.1 wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| 120 km atmosphere | Upper-air reference tests (including CUDA vs NumPy) | 5 passed; 15-wavelength CUDA comparison max relative difference `2.40e-4`. | 1.11.1 wheel. |
| Standalone CUDA reproduction | README `run_state` for `clear_34`, cold (empty work root) and warm | Both completed: 8, 6, and 6 source evaluations across the three chunks, 2,409 kernel launches each. All radiance values equal 1.10.6. | Whole-table comparison to earlier release. |
| Additional CUDA checks | CUDA test selection; upper-air with default `KSPLIT` and `SOSFUSE2_KSPLIT=0`; option combinations (with slow case); persistent service on CUDA | Selection: 67 passed, 12 skipped (11 require `clang++`, 1 CLI harness). Upper-air: 9 and 9 passed; option combinations: 25 passed; persistent service: 7 passed. | 1.11.1 wheel. |

Run records of `gate --all` and `gate --gf` matched a prerelease build predating the history classes, and `clear_34` records matched 1.10.6 in source evaluations, history storage, split-transport decision, planned GPU memory, and recorded launch counts. Repeated default and deterministic CUDA runs were not repeated; see [1.10.6](#release-1106).

## Release 1.11.0

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate before final fixes | 1,591 passed, 134 skipped, 0 failed. | Final fixes covered by targeted run below. |
| Targeted pytest | Regression, homogeneous-shell solver, doc-pointer, identity, and import modules | 319 passed. | Final candidate. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.11.0 wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| 120 km atmosphere | Upper-air reference tests (including CUDA vs NumPy) | 5 passed; 15-wavelength CUDA comparison max relative difference `2.40e-4`. | 1.11.0 wheel. |
| International Polarized Radiative Transfer (IPRT) case E1, homogeneous-shell solver | `tools/iprt_e1` run and scoring on CUDA | Repeated runs gave identical radiance arrays and matched [Validation](VALIDATION.md#homogeneous-shell-solver-opt-in). | Solver code before final error-message-only fixes. |

Standalone `clear_34` reproduction and repeated default/deterministic CUDA runs were not repeated; see [1.10.6](#release-1106).

## Release 1.10.7

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Full pytest suite | Candidate before final two fixes | 1,558 passed, 136 skipped, 0 failed. | Follow-up below covers source-replay and test-grid fixes. |
| Targeted pytest | Source replay, regression, and Stokes test modules | 80 passed. | Final candidate after both fixes. |
| CUDA regression | `gate --all` | Passed, including G-T, G-H, and G-PS. | 1.10.7 wheel. |
| Full-grid CUDA comparison | `gate --gf` vs fixed radiance table (`rtol = 1e-3`) | Maximum relative difference `7.944e-6`; 8, 7, and 7 source evaluations across the three chunks. | Identical cold and warm radiance and source arrays. |
| 120 km atmosphere | Upper-air reference tests (including CUDA vs NumPy) | 5 passed; 15-wavelength CUDA comparison max relative difference `2.40e-4`. | 1.10.7 wheel. |

Standalone `clear_34` reproduction and repeated default/deterministic CUDA runs were not repeated; see [1.10.6](#release-1106).

## Release 1.10.6

CUDA results below come from a 1.10.6 prerelease build sharing the released transport code; final pipeline-locking and plan-generation edits passed a targeted follow-up (53 passed, 4 skipped).

| Check | Case or reference | Result | Coverage |
|---|---|---|---|
| Test suite | Original order and two seeded orders | 0 failures in each run. | Prerelease build. |
| CUDA regression | `gate --all`, `gate --gf`, and 120 km atmosphere check | All passed. G-F max elementwise relative radiance difference `7.94e-6` (`rtol = 1e-3`); cold/warm radiance and source diffs `0.0`. | G-F figure is maximum over reference table. |
| Default and deterministic CUDA | Two `gate --stage` runs per mode across five fixtures | Both modes passed; within-mode repeats matched identically (max relative difference `0.0`). | Separate 1.9.0 check found elementwise equality between modes for eight point-mode tables with split transport ([Validation](VALIDATION.md#bundled-states-against-mystic-190)). |
| Sequential and persistent CUDA | G-PS parity, state isolation, and interleaving | All three passed; sequential vs persistent radiance and source agreed at `rtol = 1e-5` with absolute floor `1e-12` × reference array maximum. | Interleaving check shares one transport kernel across sequential and persistent runs. |
| Standalone CUDA reproduction | README `run_state` for `clear_34`, cold (empty work root) and warm | Both completed: 8, 6, and 6 source evaluations across the three chunks; max elementwise relative diff vs 1.9.3 was `7.3e-6` (`rtol = 1e-3`). | Whole-table comparison to earlier release. |
| Limited-memory CUDA transport (historical) | 1.2.0 full-grid reference state on fused path after reference check refused memory fallback | Standalone state run completed. | Fused-path measurements in [Stall reasons](PERFORMANCE.md#stall-reasons). |
| Additional CUDA checks | CUDA test selection and tropospheric Mie check | Selection: 10 passed, 2 skipped; tropospheric Mie passed. | Prerelease build. |

Paired, per-solar-elevation local-relative radiance statistics for default vs deterministic modes, standalone vs persistent runs, and ample- vs limited-memory paths were not recorded for the 1.10.6 deep-twilight rows.

## Format for future release records

Use one row per check as above, recording release or build, command or fixture, reference version, relevant grid and spectral mode, observed result, and any skipped or missing checks. For the three paired path checks, use identical state, inputs, and grid, and record the effective path on both sides. Report radiance differences by solar elevation through −18° both as a fraction of the reference row maximum and locally per cell, stating zero/floor handling, tolerance, and the direction and wavelength of the largest local difference.

## Earlier releases

In the table below, `state200` denotes the 200 km production grid (`top_km = 200`, `h_refine = "b2a6"`, `nchi = 109`, Legendre degree `L = 24`, `anderson_tol = 2e-4`; see [Finer and taller grids together](MODEL.md#finer-and-taller-grids-together)).

| Release | Backend and grid | What was compared |
|---|---|---|
| 1.10.1 | NumPy reference run | After moving settings, solver assembly, and storage, all table arrays and convergence records matched 1.10.0 identically. |
| 1.10.0 | CUDA, 10 GB NVIDIA GPU, full `state200` grid | Against reference tables, worst difference normalised by each solar elevation's maximum was `2.57e-6` (`clear_33`) and `7.53e-6` (`clear_02`), unchanged from before speed optimisations. Separately, G-F `change.max_rel` was `7.94e-6`; G-F, `gate --all`, and `t120` passed. |
| 1.10.0 | Experimental Apple silicon MLX, small grid | Stratospheric FX-C3 ran end to end; NumPy shadow recomputations agreed within normalised max difference ~`1e-5`. |

See [Release 1.10.0 performance](PERFORMANCE.md#release-1100) for wall times and cache states.

Engine-equivalence notes for intermediate releases:
- **1.9.3**: changed checks, cache store, run records, options, and docs only; engine matches 1.9.0 and `clear_34` tables match 1.9.2 array-for-array.
- **1.9.2** and **1.9.1**: documentation only (code matches 1.9.0, so 1.9.0 rows apply); 1.9.1 re-solved the engine side of the two MYSTIC figures and `clear_34` with 1.9.0 (*Versions behind the comparisons* in `docs/VALIDATION.md`).
- **1.5.1**: documentation only (code matches 1.5.0); added one check covering `docs/validation/mystic` (*Reproducing the figures and the records* in `docs/VALIDATION.md`).
- **1.3.3** and **1.3.4**: documentation only (code matches 1.3.2); only CI ran.
- **1.2.1** and **1.2.2**: documentation only (1.2.0 rows apply); installed source distribution (`sdist`) checks in 1.2.3 cover updated default `v2` states.

Configurations verified for 1.9.3:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv (files identical to release wheel), profile `split`: `gate --all` exit 0 matching 1.9.0 (G-R five-fixture radiance within `3.1e-5`, tables within `6.4e-6`; fixed CUDA, G-P, G-A, five G-T pairs, G-PS passed; G-H max rel diff `1.3e-6`); G-F max rel diff `8.1e-6` (`rtol = 1e-3`), cold/warm radiance and source diff `0.0`; upper-air CUDA vs NumPy max rel diff `1.9e-5`. `gate --stage --runs 2` passed with and without `SOSFUSE2_DETERMINISTIC=1` (equal outputs across all five fixtures in deterministic mode). CUDA test modules (projection batches, kernel occupancy, persistent pipeline) and `python -m sosfuse2.tests.test_tropo_mie --gpu --out <dir>` passed. On the same 10 GB GPU, `docs/PERFORMANCE.md` `clear_34` completed cold and warm, matching 1.9.2 array-for-array. |
| macOS arm64 | 3.12 | NumPy | Release tree in place (`SOSFUSE2_SKY_SOS_ROOT` unset), all modules, 6 workers: 1,365 passed, 76 skipped, 0 failed. |

Configurations verified for 1.9.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split`: `gate --all` exit 0 (G-R five-fixture radiance within `3.1e-5`, tables within `6.4e-6`; fixed CUDA, G-P, G-A, five G-T pairs, G-PS passed; G-H max rel diff `1.3e-6`); G-F max rel diff `8.1e-6` (`rtol = 1e-3`), cold/warm diff `0.0`; upper-air CUDA vs NumPy max rel diff `1.9e-5`. `gate --stage --runs 2` with `SOSFUSE2_DETERMINISTIC=1` gave equal output hashes across all five fixtures. CUDA test modules passed; `clear_34` completed cold and warm on the 10 GB GPU. |
| macOS arm64 | 3.14 | NumPy | Release tree in place (`PYTHONPATH=src`, `SOSFUSE2_SKY_SOS_ROOT` unset), file order, `PERSISTENT_TEST_DEADLINE=300`: 1,293 passed, 91 skipped, 0 failed. |
| macOS arm64, Apple silicon GPU (16 GB) | 3.12 | NumPy + MLX 0.32.4 (`SOSFUSE2_MLX=1`) | `run_state --backend numpy --reduced` on FX-N (`checks/gate_data/fixtures.json`), stratosphere disabled (aerosol optical depth [AOD] 0.02, black surface, 45 wavelengths in 3 chunks): all transport on MLX (3 first, 21 ground, 21 warm; 0 NumPy), Anderson evaluations 10/6/5 matching NumPy; table vs NumPy max diff `3.2e-6` of solar-elevation max, `2.6e-5` elementwise relative; on idle host (2 threads, 2 runs each): ~39–41 s vs 79–80 s NumPy (transport 0.1–0.2 s vs 41 s; observer queries on NumPy ~20 s in both). Fixed applies on FX-N vs NumPy golden: max rel diff `9.3e-5` (`rtol = 1e-3`). `tests/test_mlx_*.py`: 17 passed. |

Configurations verified for 1.8.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split`: `gate --all` exit 0 matching 1.7.0 (G-R five-fixture radiance and tables equal; fixed CUDA, G-P, G-A, five G-T pairs, G-PS passed; G-H max rel diff `1.4e-6`); G-F max rel diff `2.6e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. Bare `python -m sosfuse2 run_state` auto-selected `cupy` and matched the full command array-for-array. |
| macOS arm64 | 3.14 | NumPy | Release tree installed in fresh venv (`SOSFUSE2_SKY_SOS_ROOT` unset), file order: 1,246 passed, 76 skipped, 0 failed. |

Configurations verified for 1.6.1:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split`: `gate --all` exit 0 matching 1.6.0 (G-R five-fixture radiance and tables equal; CUDA, G-P, G-A, five G-T pairs, PS passed; G-H max rel diff `1.4e-6`); G-F max rel diff `2.6e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. `docs/PERFORMANCE.md` `clear_34` completed twice cold and twice warm (*Release 1.6.1 on GPU A*). |
| macOS arm64 | 3.14 | NumPy | Wheel in fresh venv, all modules except persistent-service and `test_r17_port`, file order + two random orders (`pytest-xdist`, 8 workers): 1,077 passed, 82 skipped, 0 failed in each run. |
| macOS arm64 | 3.14 | NumPy | Release tree in place (`PYTHONPATH=src`, `SOSFUSE2_SKY_SOS_ROOT` unset), all modules (`pytest-xdist`, 8 workers, `PERSISTENT_TEST_DEADLINE=900`): 1,098 passed, 74 skipped, 0 failed, 0 xfailed. |

Configurations verified for 1.6.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split`: `gate --all` exit 0. G-R five-fixture radiance and tables equal (max rel diff `0.0`; only recorded source-solve bytes differed, logged non-blocking). CUDA, G-P, G-A, five G-T pairs, PS passed; G-H max rel diff `1.4e-6` (matching 1.5.0). G-F max rel diff `2.6e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. |
| macOS arm64 | 3.14 | NumPy | Wheel in fresh venv, all modules except persistent-service and `test_r17_port`, file order + two random orders (`pytest-xdist`, 8 workers): 1,067 passed, 82 skipped, 3 xfailed, 0 failed in each run. |
| macOS arm64 | 3.14 | NumPy | Release tree in place (`PYTHONPATH=src`, `SOSFUSE2_SKY_SOS_ROOT` unset), all modules (`pytest-xdist`, 8 workers, `PERSISTENT_TEST_DEADLINE=300`): 1,083 passed, 74 skipped, 3 xfailed, 5 errors (the 5 persistent-service tests sharing one baseline exceeded 300 s under load; run alone with default deadline: 6 passed). |

Configurations verified for 1.5.2 (same numerical code as 1.5.0):

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split`: `gate --all` exit 0 matching 1.5.0 (G-H max rel diff `1.4e-6`); G-F max rel diff `2.7e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. |
| Linux x86_64 | 3.12 | NumPy | `sdist` in fresh venv outside source tree, 4 CI shards (`pytest-xdist`, 4 workers each): 930 passed, 3 xfailed, 0 failed, 78 skipped (4 module-level skips reported per shard; earlier serial run matched: 930 passed, 78 skipped, 3 xfailed). |
| macOS arm64 | 3.14 | NumPy | Earlier `sdist` in fresh venv outside source tree as in CI (empty work root, IPRT auto-fetched, no prepared oxygen collision-induced absorption [O₄] asset; environment flags covered by `test_entry_points`): 930 passed, 78 skipped, 3 xfailed, 0 failed. |

Configurations verified for 1.5.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split` (selected via 1.3.x name): `gate --all` exit 0, 78 nodes passed; G-F vs cross-GPU fixed reference max rel diff `2.7e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. |
| macOS arm64 | 3.14 | NumPy | Release tree in place (`PYTHONPATH=src`), offline, with IPRT and prepared O₄ in work root: 939 passed, 68 skipped, 3 xfailed, 0 failed; without IPRT: 751 passed, 256 skipped (188 `E_IPRT_OFFLINE`), 3 xfailed, 0 failed; README quick start in fresh venv with empty work root (O₄ + density prep, reduced solve 57 s). |

Configurations verified for 1.4.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, profile `split` (1.3.x name): `gate --all` exit 0, 78 nodes passed; G-F vs cross-GPU reference max rel diff `2.7e-6` (`rtol = 1e-3`), cold/warm diff `0.0`; state log confirmed parallel geometry adapter. |
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel installed to target dir first on `PYTHONPATH`: `checks.solver_diagnostics --backend cupy --solve --grid full --geometry-mode endpoints` exit 0 with device memory reported; `clear_86` on grid from *Finer grids with the 1.4.0 grid rules* in `docs/VALIDATION.md` (`h_refine = b2a6`, `chi_refine_deg = [88, 100]`, `L = 24`, default CUDA profile): ≤ `1.9e-7` of max per solar elevation and colour channel vs research-build table. |
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Same wheel install, profile `split`: `gate --stage` exit 0; staged repeats agreed across all 131 arrays (max diff `0.0`). |
| Linux x86_64, no `clang++` | 3.14 | NumPy | Installed from release tree in fresh venv outside tree, offline (cached IPRT + prepared O₄, `PERSISTENT_TEST_DEADLINE=1500`): 869 passed, 99 skipped (24 for missing `clang`/`clang++`, including spherical-harmonic mismatch), 2 xfailed (of 3 known), 0 failed. |
| macOS arm64 | 3.14, 3.12 | NumPy | `sdist` (3.14, 3.12) and wheel (3.14) in fresh venvs outside source tree: 14 modules (identity, grid rules, pool limit, tables from sources, entry point, layers, names, imports, doc pointers, walkthrough) gave 301 passed, 8 skipped (7 doc-pointer cases + slow walkthrough), 0 failed in each. |

Configurations verified for 1.3.2 (kernel, solver, and reference checks match 1.3.0, so 1.3.0 GPU row applies):

| Platform | Python | Backend | What was run |
|---|---|---|---|
| macOS arm64 | 3.14 | NumPy | Installed from release tree in fresh venv outside tree (default `PERSISTENT_TEST_DEADLINE`, short `TMPDIR`): 565 passed, 65 skipped, 3 xfailed, 0 failed. |

Configurations verified for 1.3.1 (kernel, solver, and reference checks match 1.3.0, so 1.3.0 GPU row applies):

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, no `clang++` | 3.14 | NumPy | Installed from release tree in fresh venv outside tree, offline (cached IPRT + synthetic O₄, `PERSISTENT_TEST_DEADLINE=1500`): 535 passed, 87 skipped (19 for missing compiler, including spherical-harmonic mismatch), 2 xfailed (joint-walk changed from xfailed to passed vs 1.3.0), 0 failed. |
| macOS arm64 | 3.14 | NumPy | Source tree, empty work root, `SOSFUSE2_OFFLINE=1`, `PERSISTENT_TEST_DEADLINE=900`, short `TMPDIR`: 504 passed, 117 skipped, 3 xfailed, 0 failed; tests that need the IPRT inputs skip with `E_IPRT_OFFLINE`. |

Configurations verified for 1.3.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Wheel in fresh venv, reference device profile (named `split` after 1.3.x): `gate --all` exit 0, 78 nodes passed; G-F vs cross-GPU reference max rel diff `2.7e-6` (`rtol = 1e-3`), cold/warm diff `0.0`. |
| Linux x86_64, no `clang++` | 3.14 | NumPy | Installed from release tree in fresh venv outside tree, offline (cached IPRT + synthetic O₄, `PERSISTENT_TEST_DEADLINE=1500`): 529 passed, 87 skipped (19 for missing compiler), 3 xfailed (of 4 known), 0 failed. |

Configurations verified for 1.2.3:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Installed `sdist` in fresh venv: `gate --all` exit 0, 78 nodes passed; `clear_34 --reduced` without `--stratosphere` enabled layer; G-F max rel diff `0.0` (`rtol = 1e-3`), cold/warm diff `0.0`. |
| macOS arm64 | 3.14 | NumPy | Installed `sdist` in fresh venv outside source tree, offline (cached IPRT + synthetic O₄): 525 passed, 65 skipped, 5 xfailed, 0 failed. |

Configurations verified for 1.2.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Installed `sdist`: `gate --all` exit 0, 78 nodes passed (G-R, G-P, G-T, G-A, H, PS); full-grid G-F reference baked via production queue matched 1.1.0 fixed table (max rel diff `0.0`, same O₄ asset). |
| macOS arm64 | 3.14 | NumPy | Installed `sdist` in fresh venv outside source tree: 524 passed, 65 skipped, 5 xfailed, 0 failed; cross-interpreter comparison vs 1.1.1 on prepared arrays of five states (with/without host cache, `rtol = 1e-6`) and reduced solve radiance/source (`rtol = 1e-5`): max rel diff `0.0`. |

Configurations verified for 1.1.1 (documentation only):

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Installed `sdist`: full-grid G-F reference baked via production queue matched 1.1.0 fixed table (max rel diff `0.0`, same O₄ asset). |
| macOS arm64 | 3.14 | NumPy | Installed `sdist` in fresh venv outside source tree: 524 passed, 65 skipped, 5 xfailed, 0 failed; README quick start (O₄ download 3 s, reduced solve 36 s). |

Configurations verified for 1.1.0:

| Platform | Python | Backend | What was run |
|---|---|---|---|
| Linux x86_64, NVIDIA GPU, CUDA 12 | 3.12 | CuPy | Release tree in place (`PYTHONPATH=src`): `gate --all` and `gate --gf` passed at 1.1.0 baselines (full-resolution state ran at `KSPLIT = 0` on this GPU). |
| macOS arm64 | 3.14 | NumPy | Installed package tests in fresh venv outside source tree: 462 passed, 0 failed, 5 xfailed; in-tree `--validate-mac` and NumPy reference arrays checked. |
| Linux x86_64, Advanced Vector Extensions 512 (AVX-512) | 3.14 | NumPy | Targeted tests: log-blend unit tests and +1 unit-in-the-last-place (ULP) test for stratosphere-off fixture, NumPy AVX-512 dispatch on and off. |
