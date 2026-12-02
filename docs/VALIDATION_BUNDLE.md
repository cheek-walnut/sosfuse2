# Proposed calculation bundle for the validation tables

The [validation record](VALIDATION.md) identifies the engine version, input
choices and scope of each comparison. A calculation bundle should retain
those versions. The following directory layout separates reusable source
code and inputs from generated results.

| Directory | Inputs and calculations to include | Result to reproduce |
|---|---|---|
| `backward-mc/` | Estimator and guide-building source, optical trees, state and surface definitions, stream keys, guide settings, seed lists and path counts per cell. Run the unguided and guided estimators where the record uses them. Keep the per-seed sums, counts and uncertainty estimates before converting spectra to luminance. | The single-state spectra and the multiple-state luminance and grid comparisons in `validation/backward_mc_*.csv` and `engine_grid_mc_556nm.csv`. |
| `mystic/` | Reuse the [eight-state recipe](validation/mystic/README.md). Supply the single-direction input writer, per-wavelength seed lists, optical species and engine table settings for the other spectral comparisons. Build the recorded libRadtran release, run uvspec, sample the corresponding engine pixels and join by physical coordinates. | Independent estimates and standard errors in the MYSTIC CSVs. |
| `direct/` | Export the 1.9.2 R, T and S optical profiles. Supply the two-scattering-point integrator source, compilation options, quadrature levels, engine grid variants, wavelength and seven directions. Save the first and second orders separately at each level. | Both finest quadrature results, the previous second-order result and the engine values in `second_order_direct.csv`. |
| `molecular/` | Supply the scalar SASKTRAN2 2026.10.1 driver, 550 nm molecular profile, geometry, 80 km boundary and source-column and angular refinements. Include the engine band calculation, its Rayleigh correction and the seven-direction reduction. | Table 12's engine/reference ratios and the last reference refinement at each solar elevation, including −18°. |
| `observations/` | Include the Koomen transcription provenance, Patat fit and floor formula, Lee chromaticity digitisation, and the input states, observer heights and viewing directions. Rebuild spectra at the stated engine versions before applying each paper's comparison procedure. Preserve the separate MYSTIC Stokes calculation for the zenith polarisation comparison. | Directional brightness ratios, twilight floor variants, purple-light event elevations, chromaticities and the two atmosphere-top luminances. |

Each directory should have a small runnable case and a full case list. Store
the input identity, acquisition terms, engine and reference-code revisions,
dependency versions, axes, units and command arguments in a manifest. Keep
per-run outputs under `runs/<case>/` and export the published columns and
rounding from those records. A replay from saved records should match the
printed deterministic values. For a new Monte Carlo sample, report both
sample sizes, estimates and standard errors.

Distribution of estimator code and original observational or optical inputs
requires established redistribution terms. A manifest entry for an input
supplied by the reader should give the source, expected digest and location.
