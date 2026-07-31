# CIMC source-envelope E1 pre-confirmation decision rule

Status: fixed before reading the cache-only source-envelope pilot result on
2026-07-31. This is an exploratory successor decision rule. It does not amend,
repair, or retroactively pass `CIMC-D0-v1.1`.

## Construct under test

The failed single consensus ray is replaced by the nonnegative cone generated
by the five source-specific, nuisance-projected unit directions of the
registered cross-scale-rotation intervention. Source identity is not supplied
when an image is scored. The original consensus-ray score remains the fixed
comparator. A rank-2 unrestricted subspace is diagnostic only and cannot
trigger confirmation.

## Cache-only discovery requirements

An independent untouched-real confirmation is authorized only if all of the
following hold on the already accessed `direction_fit[0:16]` and
`intervention_gate[0:16]` blocks:

1. five-ray NNLS-envelope pooled original-versus-weaker-intervention AUROC is
   at least 0.80;
2. the paired median score change is strictly positive in every source;
3. leave-one-source-out four-ray-envelope pooled AUROC, aggregating predictions
   made without the held-out source direction, is at least 0.75, and every
   held-out source has a strictly positive paired median score change;
4. pooled AUROC improvement over the frozen single consensus ray is at least
   0.05;
5. the five-ray Gram condition is at most 100 and its participation-ratio
   effective rank is at least 1.25.

Failure of any item stops this extension without new model forwards.

## Authorized confirmation if discovery passes

Use only the untouched `intervention_gate` ranks `[16,32)` from each of the
five registered real sources. Keep the geometry, calibrator, directions,
transform strength, feature definition, and score fixed. Extract only original
and registered weak cross-scale-rotation variants: 160 image-variant forwards
maximum. Do not run thresholds, held-out FPR, LOSO refits, fake evaluation,
GenImage, or Chameleon in this confirmation.

The confirmation succeeds only if:

1. five-ray envelope pooled AUROC is at least 0.80;
2. every source has a strictly positive paired median score change;
3. leave-one-source-out four-ray envelope pooled AUROC is at least 0.75 and
   every held-out-source paired median is strictly positive;
4. the envelope-minus-consensus AUROC difference is at least 0.05 and the
   lower endpoint of a source-stratified paired bootstrap 95% interval for that
   difference is strictly above zero (2,000 draws, seed 2026073103, NumPy
   percentile method `linear`).

Only a successful confirmation may motivate a separately frozen, small-budget
real-threshold/heldout gate. It still does not establish fake-image utility.
