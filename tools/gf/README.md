# Full-grid reference for the sosfuse2 1.17.0 checker

Use the 1.17.0 checker and companion tools with the fixed reference table from 1.10.6.
The reference table contains 81,003,052 bytes. The release record
identifies the file by SHA-256
`4a0f538d5fc58d192303b51e9437c3399362f2da3d2cb8df69a593eb661861b5`
and its radiance by
`e2620f6f90c39dcb64c44f1f865487d25af69467690e907656a73d0566f23c45`.
The second digest covers dtype, shape and C-order array bytes. The bundle also
contains this guide, the pipeline arguments in `rig/bake/bake_run.py`, and
`manifest.json` listing each payload's size and file SHA-256. The companion
source supplies the verifier and the expected pipeline arguments. Obtain that
source independently of the bundle being checked.

From the companion source root, use Python with NumPy and the installed
`sosfuse2[gpu]` dependencies. Verify before loading the bundle's Python file.
Set `BUNDLE` to the extracted directory. Install zstd and prepare the optical
inputs as described in the README's Quick start.

```sh
(
  set -e
  python tools/gf/reference.py verify "$BUNDLE"
  BUNDLE=$(cd "$BUNDLE" && pwd)
  ref="$BUNDLE/gf_L19s3_tau0p01_aod0p4_g0p65_e2620f6f90c39dcb.npz"
  SOSFUSE2_SKY_SOS_ROOT="$BUNDLE" python -B -m sosfuse2.checks.reference_checks --gf --reference "$ref" --out gf-default
  echo '{"run_file": 1, "execution": {"deterministic": true}}' > deterministic.json
  SOSFUSE2_SKY_SOS_ROOT="$BUNDLE" python -B -m sosfuse2.checks.reference_checks --gf --reference "$ref" --out gf-deterministic --settings-json deterministic.json
)
```

Use fresh output directories. In each `reference_checks.json`, inspect `checks.F.pass_`,
the axis comparisons, the cold radiance difference against the fixed table
(rtol 1e-3), and the cold/warm source and radiance differences (rtol 1e-5).
Both comparisons use atol 0. G-R records toolchain differences without
failing on them. G-P checks a fixed number of kernel applications against
NumPy. G-F exercises a converged full-grid solve for one specified state.

To stage a bundle locally, start with the original NPZ and a new directory.

```sh
python tools/gf/reference.py create "$REFERENCE_NPZ" "$BUNDLE"
```
