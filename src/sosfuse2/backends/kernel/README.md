# Try one CUDA loop

Run `python tools/try_kernel.py` from the checkout root to save a baseline. Start with the
slowest row. Its `file:line` points to the kernel entry. Find the loop below, edit it and
run the command again. [Setup and comparison](../../../../CONTRIBUTING.md#make-a-kernel-faster)

| Timing row | Where to edit | Work per thread or warp |
|---|---|---|
| `sos_fast_slim` | [SlimRay::consume_batch or shade_slim](fast_warm.cu) | A warp follows one ray. Each half shades one node, one wavelength per active lane. |
| `sos_vprod_direct`, `sos_vprod` | [vp_visit](common/visitors.cuh) | A block shares one cell's coefficients. A thread handles two or four wavelengths of one ray. |
| `sos_vprod_y` | [sos_vprod_y](ksplit_producer.cu) | A warp builds the spherical harmonic (SH) basis for one ray. |
| `sh_direction_table` | [sh_direction_table](fast_producers.cu) | A block builds two polar rows for one cell. Adjacent lanes write adjacent wavelengths. |
| `vp_c0cp_chunk`, `sh_query_ray` | [vp_c0cp_chunk and sh_query_ray](fast_producers.cu) | A warp locates nodes along a ray. For sparse queries, a block evaluates one corner. |
| `sos_fused` in `first_light.cu` | [FirstBatch::consume or FirstWave::shade](first_light.cu) | A warp visits one node for direct ground sums or two for table reads. |
| `sos_fused` in `fused_transport.cu` | [Transport::integrate_piece or consume_sample](fused_transport.cu) | A warp follows one ray. See `run` for queued rays and whole cells. |
| `hg_*` | [build_hg_table and hg_prefilter](first_light.cu) | Build and filter angular tables for ground light. |
| `fl_project`, `sh_project`, `sos_slim_proj` | [projection_radiance](projection.cu) | Threads stage weighted ray values for the moment and ground flux sums. |

Ray outputs use `[ray, FW, 4]` for the tensor components `xx, yy, zz, xz`. With 15 wavelengths,
the fast path pads each source row to 16. For one wavelength, it uses two slots for
coefficient pairs and four for aerosol records.

For a small experiment, change how [vp_publish_records](common/visitors.cuh) batches loads
before writing corner values. Keep the order of each floating-point sum and both block
barriers in `vp_visit`. If the direct producer appears, use `--only sos_vprod_direct` to
filter the report. All stages still get checked.

With Clang and the test dependencies, compare the same loop against a double-precision sum on the CPU.

```sh
python -m pytest -q src/sosfuse2/tests/test_fused_host.py -k 'split or staged or global'
```

[What limits each kernel](../../../../docs/PERFORMANCE.md#where-the-kernels-stand) · [Shared headers](../../../../docs/KERNEL.md#shared-headers) · [All entries and callers](../../../../docs/KERNEL.md#entry-points) · [More checks](../../../../docs/KERNEL.md#checks)
