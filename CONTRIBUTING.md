# Make a kernel faster

With the [GPU dependencies](README.md#install) installed, run this from the checkout root.
The first run downloads missing O₄ and density inputs and caches the geometry.

```sh
python tools/try_kernel.py
# Edit a .cu file in src/sosfuse2/backends/kernel/
python tools/try_kernel.py
```

Start with the slowest row. Find `sos_fast_slim` in [fast_warm.cu](src/sosfuse2/backends/kernel/fast_warm.cu),
`sh_direction_table` / `sos_vprod_direct` in [fast_producers.cu](src/sosfuse2/backends/kernel/fast_producers.cu),
fast first light in [first_light.cu](src/sosfuse2/backends/kernel/first_light.cu), projections in
[projection.cu](src/sosfuse2/backends/kernel/projection.cu), `sos_vprod` in
[ksplit_producer.cu](src/sosfuse2/backends/kernel/ksplit_producer.cu), or the general/KSPLIT kernel in
[fused_transport.cu](src/sosfuse2/backends/kernel/fused_transport.cu). See
[backends/kernel/README.md](src/sosfuse2/backends/kernel/README.md) for the full map and shared headers.
The table checks each stage's output. Maintainers run the remaining GPU checks.

# Your first change

Run the example from the checkout root in a virtual environment with Python 3.12 or newer.

```sh
python -m pip install -e ".[test]"
python -m sosfuse2 walkthrough
```

1. In **Input (observed)**, find the state and its single 550 nm wavelength. In **Three boundaries
   (observed)**, follow the 40 cells into the source field `(40, 163, 1)`. Check that it converged,
   then find the radiance table `(2, 4, 6, 1)` and the sample views at both solar elevations.
2. Find the feature you want to change in the [task table](AGENTS.md#where-to-start). Open the file listed under
   **Open first** and run that row's **Run after editing** command once from the checkout root. To run offline,
   set `export SOSFUSE2_OFFLINE=1` first. The walkthrough's production-runner comparison also requires `zstd` on your
   path.
3. Make your change and run the same command again.
4. Run the required offline CPU check below. Documentation, settings, output and CPU changes can
   all be developed on a supported machine without a GPU.

| Checks | When and who | What to run |
|---|---|---|
| Required offline CPU | Contributors, by default for ordinary code changes | `SOSFUSE2_OFFLINE=1 python -m pytest -q --pyargs sosfuse2.tests.test_offline_cpu` |
| Changed area | Contributors, before and after editing settings, previews, caches, optical coefficients or another feature | Use the command in the [task table](AGENTS.md#where-to-start). |
| GPU and full grid | Maintainers, before merging changes affecting CPU/GPU agreement, accelerated paths, runtime or memory | Run the relevant [GPU and full-grid checks](docs/CHECKS.md) on the target hardware. |

The required check solves an analytic exp8/triangle/keep atmosphere in an empty work root and compares
convergence, table axes and shape against fixed expectations. Its eight radiance samples must match within a relative
tolerance of `1e-3` and zero absolute tolerance. A separate test verifies that the default density reports
`E_IPRT_OFFLINE` when its inputs are missing. These are software regression checks; physical validation of the
default atmosphere uses [separate evidence](docs/VALIDATION.md).

The required command must collect tests, and every selected check must pass; skips, expected failures and unexpected
passes all fail the command. Keep reference outputs fixed when refactoring.

For CUDA work, the [kernel guide](docs/KERNEL.md#editing-a-transport-method) pairs device functions
with host code and tests. It also explains how to [compile representative programs offline](docs/KERNEL.md#optional-offline-cuda-compilation)
and map compiler diagnostics back to source files.

### Formatting changed code

Use the Ruff settings in `pyproject.toml` for Python. The checkout's `.clang-format`
sets four-space indents and keeps the include order in native, CUDA and Metal sources.
Preview the lines you touched before applying a change. For example,

```sh
clang-format --lines=10:18 src/sosfuse2/backends/kernel/fast_warm.cu
```

Keep the archived kernels under `assets/` intact. If a CUDA section or entry point moves,
update the tables in `docs/KERNEL.md` by hand.

CI also runs [Pyright](https://microsoft.github.io/pyright/). Older files with type errors are listed under
`ignore` in `pyproject.toml`. If you fix one, remove it from the list.

## Worked example

For the preview PNG save option, start with **Observation table and previews** in the [task table](AGENTS.md#where-to-start).
Suppose the product should use PNG compression level 3. In
`src/sosfuse2/tests/test_preview_png.py::test_table_preview_compression`, add
`assert levels == [3, 3]` immediately after `expected = render('product')`.
This checks the option Pillow received for the −3° and −6° images.
Run the test from the repository root with the test extra installed.

```sh
SOSFUSE2_OFFLINE=1 python -m pytest -q src/sosfuse2/tests/test_preview_png.py
```

With the current default, the assertion reports `[6, 6]`. Change
`PREVIEW_PNG_LEVEL` from 6 to 3 in `src/sosfuse2/outputs/pack_state.py` and
rerun the same command. Its `render_functions()` passes the product level to
`preview_functions.save_png(..., compress_level=...)` for both the packer and
the state runner. To expose a new Pillow option, add a keyword argument to
`save_png()` in `src/sosfuse2/outputs/preview_functions.py` and forward it there.

The test renders the same three-band table at the shared product default of 6,
overrides it to 1 for the packer, then overrides it to 9 for the runner. While
PNG bytes and compressed sizes may change, both images must keep their decoded
pixels, dimensions, 8-bit RGB mode and sRGB rendering intent of 0. The table
must keep every array name, dtype, shape and value. Preserve the product
filenames and metadata record keys.
