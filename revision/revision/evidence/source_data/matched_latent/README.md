# Matched latent-refinement source data

This addendum supplies the data for the reviewer-requested latent-refinement
comparison. Its [index](SOURCE_DATA_INDEX.json) lists the payload hashes, counts,
and provenance. The original ten-method benchmark snapshot and its provenance
index remain available in the parent directory.

| File | Contents |
|---|---|
| `matched_summary.json` | Four methods, seed-specific means, and five paired contrasts on the original held-out synthetic benchmark. |
| `matched_parent_differences.csv` | Five contrasts by eight metrics over 150 generating parents (6,000 rows). |
| `basic_vae_latent_per_case.csv` | The new Basic VAE + latent refinement results for 750 held-out synthetic volumes at three training seeds (2,250 rows). |
| `basic_vae_latent_threshold.json` | The Basic VAE + latent refinement threshold-selection curve on 750 separate validation volumes and three training seeds. The selected threshold is 0.35. |
| `basic_vae_latent_run_identity.json` | Frozen checkpoint and manifest identities, observation design, latent optimization settings, and run environment for the Basic VAE + latent refinement evaluation. |
| `five_split_validation.csv` | Four aggregate blind-region IoU values on each of five additional validation splits, with the two refined models' difference used in the paired dot plot. |
| `summarize_matched.py` | Archived aggregation and parent-bootstrap script for the four-method comparison. |
| `run_matched.py` | Archived val/test inference script for Basic VAE + latent refinement, identified by its hash in the run record. |

## Held-out synthetic test

The four methods use 750 held-out volumes from 150 synthetic generating parents
and the same observations at seeds 11, 23 and 37. The three reference method
ledgers are in [the original per-case table](../files/primary/recomputed_per_case.csv)
under method IDs `base_vae`, `geovae` and `geovae_latent`. The new ledger lists
`base_vae_latent`. The four ledgers can be joined by `sample_id`, `parent_id`,
`seed` and `mask_seed`.

For paired comparisons, average valid case–seed differences within each
generating parent. Give the 150 parent differences equal weight, and use a
pointwise 95% percentile bootstrap over parents (2,000 resamples, RNG seed
20261025). The intervals condition on the three trained fits. The four method
means use the same parent weighting. `observed_error` in the new per-case table
uses the validation-selected threshold, while `observed_error_0p5` uses the
common cutoff of 0.5. Surface comparisons retain only pairs for which both
distances are defined. The full-grid BCE metric is outside these archived
paired tables.

## Recompute the matched summary

Run this command from the addendum directory with Python and NumPy installed.
It aggregates the supplied scalar ledgers into `matched_summary.json` and
`matched_parent_differences.csv` in a new output directory.

```text
python summarize_matched.py --original-csv ../files/primary/recomputed_per_case.csv --new-csv basic_vae_latent_per_case.csv --out-dir recomputed
```

The separate `run_matched.py` script records how the Basic VAE + latent
refinement cases were produced. Running it requires the original reference
implementation, frozen manifest and grids, evaluation configuration, and
three trained Basic VAE checkpoints. The run identity records their hashes.
Those inputs are unnecessary for the scalar recomputation above.

## Five additional validation splits

Each row represents 3,500 training and 500 validation volumes. The two
architectures within each split used the same split and training seed 11.
The `geo_minus_basic_latent_blind_iou` column subtracts the Basic VAE + latent
refinement mean from the GeoVAE + latent refinement mean. The five differences
describe variation across data splits. The held-out-test bootstrap does not
apply to these validation means.

The addendum contains scalar results only. It excludes case-level records and
identifying metadata for confidential material, split manifests for the additional
validation exercise, coordinates, geometry, prediction arrays and fitted weights.
