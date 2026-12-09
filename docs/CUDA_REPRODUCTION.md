# Reproducing CUDA results

## Manual CI run

The manual continuous-integration (CI) CUDA workflow compares two installed CUDA tables against NumPy via `tests/test_upper_air.py::test_cuda_upper_reference` at wavelength widths 1 and 15. Both widths exercise the 120 km fixture across three transport applications; width 15 also verifies the effective split-transport (`KSPLIT`) mode. The job fails on a missing graphics processing unit (GPU), a skipped comparison, a missing width, or any difference exceeding relative tolerance (`rtol`) `1e-3` with absolute tolerance (`atol`) `0`. The workflow uses pinned International Polarized Radiative Transfer (IPRT) inputs and the test suite's synthetic oxygen collision-induced absorption (O₄) asset (see [Checks](CHECKS.md)).

The workflow accepts manual dispatch only and requires a protected `main` branch, repository variable `CUDA_CHECKS_ENABLED=true`, environment `cuda-checks`, and a Linux x86_64 GPU runner labelled `cuda-validation` with a CUDA 12 driver and Python 3.12. Confirm the label and driver with the runner administrator before enabling; a skipped job supplies no GPU evidence.

| Runner option | Isolation and operating requirements |
|---|---|
| Paid hosted GPU runner | Provision a fresh hosted virtual machine (VM) per job mapped to the workflow's Linux GPU label. Verify account availability, approve spending limits, and retain the job timeout. |
| Self-hosted GPU | A fork pull request (PR) can execute arbitrary workflow code targeting an available label, exposing files, network access, and later jobs on a shared or persistent host. Use an ephemeral VM destroyed after each job and isolated from other networks, caches, credentials, and host sockets. |

Before attaching a self-hosted runner, an administrator must restrict its runner group outside the repository to this repository **and** the specific workflow path at `refs/heads/main`; labels, in-file branch conditions, and manual triggers alone cannot prevent other workflows from claiming the runner. Where workflow-level restrictions are unavailable, use a hosted runner or dispatch from a separately controlled repository. Protect workflow and build-input changes with branch review, restrict the `cuda-checks` environment to `main` with an independent reviewer, keep fork PR jobs on disposable public central processing unit (CPU) runners, and exclude PR checkouts, PR artifacts, PR caches, and dispatch-supplied code or refs from the CUDA job. Pin and review action revisions on self-hosted setups; the job requests read-only source access and discards its Git credential after checkout.

## Comparing two devices

Select two distinct GPU models with different automatic arithmetic defaults, a shared CUDA 12 software stack, and the same local release 1.15.0 wheel. Place the two IPRT input files and prepared O₄ JSON file from the quick start under `iprt/` and `assets/` inside `"$INPUTS"`, respectively (the solver builds the density asset from these inputs). Run each device with one visible GPU and `PYTHONPATH` unset:

```sh
python tools/cuda_compare.py run gpu-a "$INPUTS" --wheel "$WHEEL"
# On the second machine
python tools/cuda_compare.py run gpu-b "$INPUTS" --wheel "$WHEEL"
# With both completed directories on one machine
python tools/cuda_compare.py judge gpu-a gpu-b comparison.json
```

Each run solves `clear_34` on the default 45-band grid six times—twice with native defaults and four times across the 2 × 2 combinations of `FMAD` (fused multiply-add contraction) and `FASTMATH` (fast-math kernel branch and reduced-precision division/square root) set to 0 or 1—using a fresh process and empty caches per solve. Within one device, comparisons isolate each flag while holding the other fixed; across devices, equal explicit settings control these two flags, while other profile, hardware and driver differences can remain; native runs also include profile differences. Keep `device.json` and each arm's table, metadata, and log locally, and label devices `GPU A` and `GPU B` in public summaries.

For each solar elevation, the judge reports the maximum absolute spectral-radiance difference normalised by that elevation's maximum absolute reference value, along with the count of cells exceeding `rtol = 1e-3`, `atol = 0` (`rtol = 1e-5` for the default and repeat runs on the same device). For the product check, spectra are integrated with the table's CIE 1931 `XYZ` weights, retaining pixels with reference luminance `Y` at least 1 % of that elevation's cosine-weighted mean `Y` and weighting by the cosine of view elevation. The judge reports pooled relative `Y` root-mean-square (RMS) error and the weighted 95th percentile of CIE 1976 chromaticity difference `Δu′v′` (direct weighted order statistic) against limits of 0.122 % and `2.9e-4`. A nonzero exit status after writing `comparison.json` signals one or more threshold crossings; failed or incomplete solves leave their logs in the arm directory.
