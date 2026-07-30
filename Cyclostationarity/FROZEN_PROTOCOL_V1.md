# Cyclostationarity frozen protocol v1

Frozen on: 2026-07-28  
Environment: `EIT`  
Status: no feature, split, score, or decision-rule changes are allowed after
Phase A results are read.

## Scope

The project tests whether decoder-stage resampling produces stable,
frequency-selective cyclic coupling. It does not currently claim a universal
AIGC detector. Polyphase MAE remains frozen.

## Fixed data protocol

- Dataset: `D:\Genimage-Tiny`.
- Canonical real source: `imagenet_ai_0419_biggan`.
- Native primary split: 48 discovery real, 48 calibration real, 48 test real,
  and 24 test fake images per generator.
- JPEG95 sensitivity split: 32 discovery real, 32 calibration real, 32 test
  real, and 16 test fake images per generator.
- Calibration unit: image, never local window.
- Duplicate real copies in other generator directories are excluded.

## Fixed signal estimator

- Residual: channel-wise 4-neighbour Laplacian.
- Window: 64×64 Hann.
- Integer stride: 16 pixels.
- Maximum windows per image: 16.
- Radial aggregation support: `[0.08, 0.48]` cycles/pixel.
- Cyclic statistic: RGB mean of the per-channel 0.90 quantile of
  magnitude-squared cyclic coherence.
- Architecture separations in 64-bin windows: `{4, 8, 16, 32}`.
- Orientations: horizontal, vertical, diagonal, anti-diagonal.
- Architecture bank size: 16.
- Image score: maximum one-sided robust z-score.
- Robust center/scale: discovery-real median and `1.4826 × MAD`.
- Conformal calibration: calibration-real images only.

## Fixed Phase A analyses

### Polyphase ablation

The only evaluated scale sets are:

`{2}`, `{4}`, `{8}`, `{2,4}`, and `{2,4,8}`.

Each bank is fitted independently on discovery real images. It is compared
against the frozen six-dimensional PSD bank using paired hierarchical
bootstrap.

### Matched random-frequency universe

- Candidate separations: all even bins from 2 through 32.
- Architecture separations are excluded from random controls.
- Every bank contains four separations in each of the four fixed
  orientations, for 16 total features.
- Approximate separation strata:
  - architecture 4 → controls `{2,6}`;
  - architecture 8 → controls `{6,10,12}`;
  - architecture 16 → controls `{12,14,18,20}`;
  - architecture 32 → controls `{24,26,28,30}`.
- Duplicate features inside a bank are forbidden.
- Number of banks: 1000.
- Random seed: 20260728.
- Reported quantity: empirical specificity percentile, not a mechanism
  p-value.

### Jitter banks

- Inward jitter: separation minus 2 bins.
- Outward jitter: separation plus 2 bins.
- Nyquist separation 32 has no distinct outward neighbour under the real DFT;
  its outward entry aliases to separation 30. This degeneracy is reported and
  the p2 component is not interpreted as an independent symmetric-jitter test.

### Group statistics

- Pooled AUROC.
- Macro-generator AUROC.
- Worst-generator AUROC as a descriptive quantity.
- Hierarchical bootstrap: resample real images; resample generator groups;
  then resample fake images inside selected groups.
- Leave-one-generator-out macro sensitivity.
- Bootstrap replicates: 2000.
- All differences use paired bootstrap draws.

## Fixed later-stage criteria

Phase B maps each decoder stage to output frequencies using central
differences at relative RMS perturbations `{1e-3, 3e-3, 1e-2}`.

Phase C uses baseline, stage-wise acute AA, all-stage AA, PSD-matched output
control, matched control frequencies, and window-level amplitude/phase
diagnostics.

Proceed to matched decoder training only if:

1. a preregistered stage has a larger target-frequency reduction than its
   matched control bank after Holm correction;
2. the affected frequencies match the frozen stage response family;
3. at least one auxiliary specificity condition passes.

