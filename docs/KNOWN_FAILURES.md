# Known failures

Releases 1.6.1 through 1.12.1 marked no test as an expected failure. Since release 1.13.0, the CUDA test
`tests/test_layered_default.py::test_cuda_solar_grazing_against_numpy` marks a known limit of homogeneous air shells
near the solar axis (see *Homogeneous air shells* in
[The CUDA kernel source](KERNEL.md#changing-a-profile-or-extinction-formula)). Through 1.14.1 it was one strict
expected failure. It now reports each air case, angle and quantity as its own case: on a CUDA device 9 cases are outside
the tolerance and are strict expected failures, and the other 21 cases are checked like any test. A strict expected
failure that starts to pass fails the run until the case is moved. Only a failed comparison counts as an expected
failure: an error while compiling or preparing the probe is reported as errors and fails the run.
Without CuPy or a CUDA device its 30 cases skip, and the suite reports no expected failures.

## Environment-dependent cases

Several tests depend on host configuration:

- Kernel syntax tests skip when neither `clang++` nor `clang` is on `PATH`.
- Persistent-queue tests fail with `TimeoutExpired` if `PERSISTENT_TEST_DEADLINE` is too short for the host, and skip on macOS with `E_SOCKET_PATH_TOO_LONG` when `TMPDIR` pushes the Unix socket path (including its null terminator) past 104 bytes.

See tier 1 of [Checks](CHECKS.md#1-any-machine-no-gpu-no-upstream-research-checkout-public-ci) for full test requirements.
