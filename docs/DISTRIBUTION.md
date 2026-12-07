# Distribution and proposed support policy

For release 1.13.1, install from a tagged checkout or a locally built distribution. On a Unix host with the Python `build` frontend installed, verify a candidate build in a fresh virtual environment against a wheelhouse holding runtime dependencies:

```sh
python -m build --outdir dist
python -m pip install --no-index --find-links "$WHEELHOUSE" dist/*.whl
python -m sosfuse2 --help
```

The default build creates a source distribution (`sdist`) and builds the wheel from it; Hatchling reads the version from `foundation/version.py`. Verify that both archives contain the licence notices, CUDA source, native helper sources, bundled optics, and numeric references (the `sdist` also includes documentation, validation comma-separated-values [CSV] files, and reproduction tools). Record the tested wheel's cryptographic digest alongside CUDA results. Before a first package-index release, review the distribution name, version availability, project ownership, and publishing permissions.

| Runtime | Proposed support |
|---|---|
| Linux x86_64 and macOS arm64, Python 3.12+ | Exercise the offline NumPy path on the continuous-integration (CI) interpreter matrix and publish tested combinations in `TESTED.md`. |
| Linux arm64 | Supported by the 32-bit floating-point (FP32) flush-to-zero helper; verify installation and a reduced solve before listing a distribution as tested. |
| Linux x86_64 with CUDA 12 | Install the `gpu` extra with a compatible NVIDIA driver and verify a CUDA table and state solve using the candidate wheel. |
| macOS arm64 with MLX | Experimental Apple silicon graphics processing unit (GPU) backend; see limitations in `ENVIRONMENT.md`. |
| Native Windows, macOS x86_64, Python 3.11 | Unsupported. The solver relies on Unix resource accounting and file locks, and the NumPy reference requires a supported FP32 flush-to-zero implementation. |

Although the `py3-none-any` wheel contains portable Python and source assets, its tag does not imply operating-system (OS) support. On Windows, run Linux checks inside a Linux environment; Windows Subsystem for Linux (WSL) requires separate installation and verification before claiming support.

## Reducing setup requirements

- **Build and compiler toolchains.** Building a wheel requires Hatchling. A C++ compiler is needed only for selected diagnostics and tests, host column integration has an optional C99 fast path, and the `gpu` extra supplies NVIDIA Runtime Compilation (NVRTC). Keep the base install minimal and test the fallback on systems without a compiler toolchain.
- **Archive compression.** The state runner requires the `zstd` executable on `PATH` to write compressed archives. Any future Python-binding codec must verify compressed-stream interoperability, archive members, and error handling across both readers before replacing the writer.
- **Optical inputs.** Prepare optical inputs once in a writable work root and reuse them offline: International Polarized Radiative Transfer (IPRT) inputs are verified by SHA-256 digest, and oxygen collision-induced absorption (O₄) preparation and source terms are documented in `THIRD_PARTY.md`. Keep the dependency wheelhouse separate from the prepared data cache. Future releases should add a checksum inventory and a preflight check for missing inputs, bundling third-party files only where redistribution terms are established.

See the [installation instructions](../README.md#install), [platform results](TESTED.md), [checks](CHECKS.md), and [third-party data notices](../THIRD_PARTY.md).
