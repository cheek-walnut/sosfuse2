# Reproducing CUDA results

## Manual CI run

The CUDA workflow compares two installed CUDA tables with NumPy using
`test_cuda_upper_reference` at widths 1 and 15. Each width exercises the
120 km fixture and three transport applications. The wider case also checks
the effective KSPLIT mode. A missing device, a skipped comparison, a missing
width or a difference above rtol 1e-3 (atol 0) fails the job. The tests use
pinned IPRT inputs and the test suite's synthetic O₄. See [Checks](CHECKS.md).

The workflow accepts only a manual dispatch. It requires a protected
`main`, a repository variable `CUDA_CHECKS_ENABLED=true`, an environment
called `cuda-checks`, and a Linux x86_64 GPU runner labelled
`cuda-validation` with a CUDA 12 compatible driver and Python 3.12 support.
Check the label and driver with the runner administrator before enabling it.
A skipped job provides no GPU evidence.

| Runner option | Isolation and operating requirements |
|---|---|
| Paid hosted GPU runner | Use a fresh hosted VM per job and map its assigned Linux GPU label to the workflow. Check availability for the account, approve the spending limit, and retain the job timeout. |
| Self-hosted GPU | A fork PR can supply arbitrary code and can introduce its own job targeting an available label. On a persistent or shared runner this exposes files, network access and subsequent jobs. Use an ephemeral VM destroyed after one job, isolated from other networks, caches, credentials and host sockets. |

Before assigning a self-hosted runner, restrict its runner group to this
repository **and** the selected workflow path at `refs/heads/main`. An
administrator must enforce this restriction outside the repository. A label,
an in-file branch condition and a manual trigger alone cannot restrict other
workflows. Where workflow-level runner restrictions are unavailable, use the
hosted option or dispatch only from a separately controlled repository.
Protect changes to the workflow and build inputs with branch review. Configure
the environment to allow only main and require an independent reviewer.
Keep fork PR jobs on disposable public CPU runners. Keep the CUDA job free of
PR checkouts, PR artifacts, PR caches, and dispatch-supplied code or refs.
Use pinned, reviewed action revisions on a self-hosted installation. The job
requests read-only source access and checkout discards its Git credential.

## Comparing two devices

Use two distinct GPU models that select different automatic arithmetic
defaults. Choose a common CUDA 12 software stack and install the same local
1.12.0 wheel in each environment. Use the same two IPRT input files and
prepared O₄ JSON from the quick start. Under the input directory they belong
in `iprt/` and `assets/`, respectively. The solver builds density from
the inputs. Run on one visible device with an unset PYTHONPATH.

```sh
python tools/cuda_compare.py run gpu-a "$INPUTS" --wheel "$WHEEL"
# On the second machine
python tools/cuda_compare.py run gpu-b "$INPUTS" --wheel "$WHEEL"
# With both completed directories on one machine
python tools/cuda_compare.py judge gpu-a gpu-b comparison.json
```

Each run solves `clear_34` on the default grid with 45 bands. It repeats the
native defaults twice and solves four more times with FMAD and FASTMATH set
independently to 0 and 1. Each solve starts a new process and uses fresh
caches. The first bit controls FMA contraction. The second selects the kernel
FASTMATH branch and the precision options for division and square root.
Per-device comparisons isolate each flag with the other held fixed. Across
devices, equal explicit settings control these two flags, while the native
comparison includes other profile differences and any driver differences.
Retain `device.json` and each arm's table, metadata and log locally.
Use GPU A and GPU B labels in public summaries.

Each solar elevation has a row for the maximum absolute spectral-radiance
difference divided by that elevation's maximum absolute reference value,
and a count outside the cell-wise tolerance of rtol 1e-3 with atol 0.
For the product comparison, integrate spectra with the table's XYZ weights,
retain reference pixels above or equal to 1% of the elevation's cosine-weighted
mean Y, and use the cosine of view elevation as the pixel weight. Report the
pooled relative Y RMS and the weighted 95th percentile of Δu′v′ (direct
weighted order statistic). Limits are 0.122% and 2.9e-4. A nonzero exit after
writing the comparison indicates one or more threshold crossings. A failed
or incomplete solve leaves its log in the arm directory.
