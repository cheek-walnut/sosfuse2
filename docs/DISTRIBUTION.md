# Distribution and proposed support policy

For 1.12.0 use a tagged checkout or a locally built distribution. To check a
candidate on a Unix host with the build frontend installed, run

```sh
python -m build --outdir dist
python -m pip install --no-index --find-links "$WHEELHOUSE" dist/*.whl
python -m sosfuse2 --help
```

Run the last two commands in a fresh environment; the wheelhouse must include
the runtime dependencies. The default build makes an sdist and builds the
wheel from that sdist. Hatchling reads the version from
`foundation/version.py`. Check both archives for the licence notices, CUDA
source, native helper sources, bundled optics and numeric references. The
sdist also carries the documentation, validation CSVs and reproduction tools.
Use the tested wheel's digest when recording CUDA results. Review the
distribution name, version availability, project ownership and publishing
permissions before a first index release.

| Runtime | Proposed support |
|---|---|
| Linux x86_64 and macOS arm64, Python 3.12+ | Exercise the offline NumPy path on the CI interpreter matrix. Publish specific tested interpreter and platform combinations in TESTED.md. |
| Linux arm64 | The FP32 flush-to-zero helper supports this architecture. Verify installation and a reduced solve before listing a distribution as tested. |
| Linux x86_64 with CUDA 12 | Install the gpu extra and supply a compatible NVIDIA driver. Verify a CUDA table and a state solve with the candidate wheel. |
| macOS arm64 with MLX | Experimental, with the limitations in ENVIRONMENT.md. |
| Native Windows, macOS x86_64, Python 3.11 | Outside the current solver support policy. The solver uses Unix resource accounting and file locks. The NumPy reference requires a supported FP32 flush-to-zero implementation. |

A `py3-none-any` wheel contains portable Python and source assets. Its tag
does not guarantee that the runtime's OS facilities exist. Run the Linux
checks within a Linux environment if using Windows; WSL requires its own
installation and verification before claiming support.

## Reducing setup requirements

* Building a wheel requires Hatchling. A C++ compiler is used for selected
  diagnostics and tests. Host column integration has an optional C99 fast
  path, and the CUDA extra supplies NVRTC. Keep the base install small and
  test the supported fallback on systems without a toolchain.
* The state command checks for the zstd executable and writes a compressed
  archive. A future optional codec implementation could use a compatible
  Python binding. Verify compressed-stream interoperability, archive members,
  error handling and verification on both readers before changing the writer.
* Prepare optical inputs once in a writable work root and reuse them offline.
  IPRT verifies the two original files by SHA-256. O₄ preparation and source
  terms are documented in THIRD_PARTY.md. A wheelhouse of Python dependencies
  and a separately prepared data cache serve different purposes. For future
  releases, provide a checksum inventory and a preflight for missing inputs;
  include third-party files only with established redistribution terms.

See the [installation instructions](../README.md#install),
[platform results](TESTED.md), [checks](CHECKS.md) and
[third-party data notices](../THIRD_PARTY.md).
