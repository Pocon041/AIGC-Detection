# CIMC soft-nuisance E2 fixed discovery rule

Status: fixed on 2026-07-31 before reading any soft-nuisance matched-filter
score. This is one bounded, cache-only failure-driven successor. It does not
repair or alter `CIMC-D0-v1.1`.

## Motivation and fixed candidates

The cache-only group attribution showed that weak input-domain rotation changes
raw R/H/U features, while the full within-source whitening plus hard nuisance
projection introduces large destructive R-U and R-H cross terms. E2 tests
whether continuous variance downweighting preserves the paired effect without
declaring known source directions to have infinite nuisance variance.

Using the unchanged affine-calibrated 19D CIMC feature, fit a robust diagonal
coordinate center/scale and source-balanced **total-real** covariance on
`scale_original` (64 images/source). Fit the rotation effect on
`direction_original` versus `direction_rotation_fit` (16/source): robust-
standardize the paired deltas, unit-normalize each source median, and average
the five units to obtain `d`.

Only these three fixed matched filters are candidates:

1. `full_total`: `w = inverse(C_total) d`, with Ledoit-Wolf total covariance;
2. `semantic_block`: zero covariance entries across the immutable
   `R[0:9], U[9:12], C[12:15], K[15:17], H[17:19]` blocks before inversion;
3. `diagonal_total`: retain only total-real coordinate variances.

Every covariance is symmetric FP64 and uses an eigenvalue floor of `1e-8`.
Normalize each `w` to unit L2 norm. No coordinate, sign, block, or candidate
may be changed after results. The old hard-projected consensus ray is the fixed
comparator, not a selectable candidate.

## Cache-only roles

- `scale_original`, 64/source: affine calibration and total-real covariance;
- `direction_original` plus `direction_rotation_fit`, 16/source: paired effect;
- `intervention_original` plus `intervention_rotation_gate`, 16/source:
  discovery selection and weak-intervention sensitivity;
- `predictor_original`, 32/source: worst-source higher-95% threshold;
- `reference_original`, 16/source: independent real FPR gate;
- `reference_jpeg95` and `reference_resize0875`, 16/source: benign stress.

Choose the candidate by highest minimum source intervention AUROC, then pooled
AUROC, then lower covariance freedom in the order diagonal, block, full. This
selection reuses the discovery intervention and is not a performance estimate.

Post-predictor calibration LOSO recomputes affine calibration, robust scaling,
total covariance, effect direction, selected candidate score and threshold
using the other four sources, then scores the held-out source's
`reference_original` rows. The globally real-trained predictor remains fixed.

## Frozen Go/No-Go

Independent confirmation is authorized only if the selected discovery
candidate satisfies every item:

1. weak-rotation pooled AUROC at least 0.80;
2. every source paired median score change strictly positive;
3. minimum source-specific weak-rotation AUROC at least 0.65;
4. pooled AUROC improvement over the old hard-projected consensus ray at least
   0.10;
5. reference-real overall FPR at most 0.05, every source FPR at most 0.10, and
   every post-predictor calibration LOSO FPR at most 0.10;
6. pooled JPEG95 and resize-0.875 FPR each at most 0.15;
7. all scales, covariance eigenvalues, weights and scores finite.

Failure of any item permanently stops this rotation-surrogate/CIMC rescue. A
pass authorizes only a separately frozen original-plus-rotation confirmation
on untouched intervention ranks `[16,32)` (160 forwards), never fake,
GenImage, or Chameleon access.

## Safety and claim boundary

The discovery must strictly validate existing raw-cache fingerprints and may
not open/hash source images, load/hash a predictor, run a forward, or access a
fake/GenImage/Chameleon path. Passing would establish sensitivity to the exact
registered rotation control only; it would not establish a generator or
Nyquist causal mechanism.
