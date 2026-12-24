# Try one CUDA loop

Run `python tools/try_kernel.py` from the checkout root to save a baseline. Start with the
slowest row. Its `file:line` points to the kernel entry. Find the loop below, edit it and
run the command again. [Setup and comparison](../../../../CONTRIBUTING.md#make-a-kernel-faster)

| Timing row | Where to edit | Work per thread or warp |
|---|---|---|
| `sos_vprod` | [vp_visit](common/visitors.cuh) | A block shares one cell's coefficients. Each thread sums four wavelengths for one ray. |
| `sos_fused` in `first_light.cu` | [FirstBatch::consume or FirstWave::shade](first_light.cu) | A warp visits one node for direct ground sums or two for table reads. |
| `sos_fused` in `fused_transport.cu` | [Transport::consume_sample or integrate_warm_batch](fused_transport.cu) | A warp follows one ray. [FusedCells](common/fused_cells.cuh) schedules rays and projects cells. |
| `hg_strato_direction_table`, other `hg_*` | [build_hg_table and hg_prefilter](first_light.cu) | Build and filter angular tables for ground light. |
| `sos_slim_proj` | [sos_slim_proj](projection.cu) | A block reads stored spherical harmonics (SH) for one tile of moments. |
| `fl_project` | [projection_radiance](projection.cu) | A block projects one cell in batches of eight rays. |
| `sos_vprod_y` | [sos_vprod_y](ksplit_producer.cu) | A warp builds the SH basis for one ray. |
| `sos_vprod_direct` | [vp_visit](common/visitors.cuh) | Each thread sums two wavelengths for one ray. |
| `sos_fast_slim` | [SlimRay::consume_batch or shade_slim](fast_warm.cu) | A warp follows one ray. Each half shades one node, one wavelength per active lane. |
| `sh_direction_table` | [sh_direction_table](fast_producers.cu) | A block builds two polar rows for one cell. Adjacent lanes write adjacent wavelengths. |
| `sh_project` | [sh_project](projection.cu) | A block builds and projects a group of SH orders. |
| `vp_c0cp_chunk`, `sh_query_ray` | [vp_c0cp_chunk and sh_query_ray](fast_producers.cu) | A warp locates nodes along a ray. For sparse queries, a block evaluates one corner. |
| `query_owners` | [query_owners](fast_producers.cu) | A warp marks the source cells touched by a query ray. |
| `vp_source_nonzero` | [vp_source_nonzero](../visitor_plan.cu) | Threads check one source value each and vote once per block. |

Ray outputs use `[ray, FW, 4]` for the tensor components `xx, yy, zz, xz`. With 15 wavelengths,
the fast path pads each source row to 16. For one wavelength, it uses two slots for
coefficient pairs and four for aerosol records.

## Which branch of sos_fused runs?

A timing row can combine several passes. For [fused_transport.cu](fused_transport.cu), match the variant in
[KSPLIT_VARIANTS](../flags.py) to [TransportPolicy](common/policy.cuh).
They all set `SINV` (`column_records`). The host also sets `LAUNCH_RAY_LIMIT` for `slimray`.
A default run uses `record`, then `slimray` for multiple scattering and `slim` for ground light.
`prod` runs only with `SOSFUSE2_KSPLIT=1` or `SOSFUSE2_KSPLIT_VERIFY=1`.

| Variant | Additional defines | Branch |
|---|---|---|
| `record` | `RECORD` | `record` saves optical columns. |
| `prod` | `PROD` | `producer` writes aerosol radiance at cell corners. |
| `slim` | `SLIM` | `consumer` reads the corners and projects whole or split cells. |
| `slimray` | `SLIM`, `WARM_RAYSPLIT`, `SLIM_RAYS` | `consumer` processes two samples at a time on each queued ray. `sos_slim_proj` projects them later. |
| `slimdump` | `SLIM`, `SLIM_RAYDUMP` | `consumer` also stores per-ray values; only for `SOSFUSE2_KSPLIT_VERIFY`. |

A state with polarized aerosols compiles the same file with `AEROSOL_POL` and without KSPLIT. Its loops are
`shade_polarization` there and `PolProjection` in [polarization.cuh](common/polarization.cuh).

Outside KSPLIT, `FAST_WARM` selects `integrate_warm_batch` and `shade_compact_corners` in `sos_fused`. The separate
[fast_warm.cu](fast_warm.cu) entry is `sos_fast_slim`.

## Try a producer change

Change how [vp_publish_records](common/visitors.cuh) batches loads before writing corner
values. Use `--only sos_vprod` to filter the report. All stages still get checked.

## Check on a CPU

With Clang and the test dependencies, these compile the real loops for the CPU:

```sh
# sos_vprod and sos_vprod_direct, against a double-precision sum
python -m pytest -q src/sosfuse2/tests/test_fused_host.py -k 'split or staged or global'
# First light, against the exact solution for constant air (air scattering of ground light is not covered)
python -m pytest -q src/sosfuse2/tests/test_fast_transport.py -k first_ray
```

The first command gives 35 rays nine records each, with an idle cell and wavelength padding, and allows
an error of 1e-5. You may [reorder a sum](../../../../docs/KERNEL.md#checks): the comparison on a GPU allows 1e-3.
Keep both barriers in `vp_visit`, because the CPU check does not notice when the second one is missing.
To compile for a GPU without having one, use [check_cuda.py](../../../../docs/KERNEL.md#optional-offline-cuda-compilation) on Linux.

[What limits each kernel](../../../../docs/PERFORMANCE.md#where-the-kernels-stand) · [Shared headers](../../../../docs/KERNEL.md#shared-headers) · [All entries and callers](../../../../docs/KERNEL.md#entry-points) · [More checks](../../../../docs/KERNEL.md#checks)
