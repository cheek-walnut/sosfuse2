# Known failures

Since release 1.6.1 (through 1.12.1), the test suite has no cases marked as expected failures.

## Environment-dependent cases

Several tests depend on host configuration:

- Kernel syntax tests skip when neither `clang++` nor `clang` is on `PATH`.
- Persistent-queue tests fail with `TimeoutExpired` if `PERSISTENT_TEST_DEADLINE` is too short for the host, and skip on macOS with `E_SOCKET_PATH_TOO_LONG` when `TMPDIR` pushes the Unix socket path (including its null terminator) past 104 bytes.

See tier 1 of [Checks](CHECKS.md#1-any-machine-no-gpu-no-upstream-research-checkout-public-ci) for full test requirements.
