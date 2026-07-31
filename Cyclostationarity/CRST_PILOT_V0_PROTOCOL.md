# CRST-Pilot-v0 fixed real-only protocol

Status: fixed on 2026-07-31 before reading any CRST score result. This is a
cache-only exploratory pilot and is not an amendment to `CIMC-D0-v1.1`.

## Hypothesis

The calibrated conditional predictor has already established that low-frequency
context predicts real-image SWT detail coefficients. Existing NLL, tail and
low-dimensional cone scores largely summarize how much innovation remains.
CRST instead tests how the standardized innovations are arranged across space,
scale, orientation and polyphase classes.

For band (b), use the frozen affine calibration

\[
z_b=(q_b-c_b)/a_b,
\qquad q_b=(H_b-\widehat\mu_b)/\widehat s_b,
\]

clip (z_b) to `[-4,4]`, and remove its spatial mean. No generated image,
artificial intervention direction or source identity is used to choose a
coordinate or sign.

This bank is **structure-dominant and contains no explicit total-energy
coordinate**. It is not claimed to be exactly energy-free: clipping can change
which locations saturate under a gain change, and fixed numerical floors break
exact homogeneity at zero energy.

## Fixed 28-dimensional structure bank

All correlations are circular and energy-normalized on the complete cached
`192x192` maps. The registered invariance applies only when the same two-
dimensional circular roll is applied jointly to all nine maps, for shifts
`(1,0)`, `(0,1)`, `(7,-11)`, `(64,65)`, and `(191,193)`. It is a feature-level
algebraic audit, not an assertion that the SWT/predictor pipeline is invariant
to an input-image translation. Independent per-band shifts are not covered.

A normalized correlation is fixed to zero when its norm product is at most
`1e-15`. Robust coordinate scale is `max(1.4826*MAD,1e-8)`. Ledoit-Wolf uses
scikit-learn with `assume_centered=True` after subtracting each source mean;
covariance eigenvalues are floored at `1e-10`. The nuisance rank uses the
standard SVD tolerance `max(shape)*eps*largest_singular_value`; no feature is
silently deleted.

1. Twelve within-scale autocorrelations: at each of three scales, average over
   the three orientations and horizontal/vertical directions for lags
   `1,2,4,8`.
2. Four adjacent-scale contrasts: for scale pairs `(1,2)` and `(2,3)` and
   shifts `4,8`, take the median over matched orientations of aligned
   correlation minus the mean horizontal/vertical shifted correlation.
3. Three cross-orientation correlations: at each scale, average the three
   zero-lag orientation-pair correlations.
4. Nine polyphase modulation ratios: for each scale and period `2,4,8`, form
   the phase-grid means of orientation-averaged squared innovation. The score
   is non-DC 2D-DFT energy divided by DC energy plus `1e-12`.

No coordinate may be removed or reweighted after observing the results.

## Real null and scalar score

Use `scale_original` ranks `[0,64)` from each of the five sources to refit the
source-balanced affine calibration and the CRST null. Let
`y=(g-pooled_median)/max(1.4826*MAD,1e-8)`, let `mu_s` be each source mean of
`y`, and let `mu_bar` be their equal-source mean. Fit the pooled within-source
Ledoit-Wolf covariance to `y-mu_s`, whiten in FP64, and project out the span of
the four or fewer contrasts `W(mu_s-mu_bar)`. The scalar score is

\[
T_{\mathrm{CRST}}(x)=\|P_\perp W(y(x)-\mu_{\mathrm{bar}})\|_2^2.
\]

This is an omnibus covariance-structure score. It is not a Gaussian NLL,
conditional-gain statistic, learned intervention ray, or fake classifier.

## Fixed cache-only roles

- `scale_original`, 64/source: affine calibration and null geometry;
- `predictor_original`, 32/source: scalar threshold calibration;
- `direction_original`, 16/source: untouched real FPR gate;
- `intervention_original` and `intervention_rotation_gate`, 16/source: paired
  input-domain rotation positive control;
- `reference_original`, `reference_jpeg95`, and `reference_resize0875`,
  16/source: paired benign post-processing stress.

For each threshold source, use NumPy `method="higher"` at 0.95 and deploy the
maximum of the five source thresholds. An image is anomalous only when
`T_CRST > threshold`; ties are normal.

This is a fixed empirical threshold followed by an independent empirical FPR
gate. With 32 calibration rows per source it is not called conformal and has no
nominal 5% finite-sample or unknown-source coverage guarantee.

Complete post-predictor calibration LOSO recomputes affine calibration, robust
statistics, covariance, source span and threshold from the other four sources,
then scores the held-out source's `direction_original` rows. The V4 predictor
itself remains the globally frozen real-trained predictor, so this is not a
predictor-training LOSO claim.

## Frozen Go/No-Go

The pilot passes only if every condition holds:

1. maximum 28D feature error under registered circular map shifts is at most
   `1e-10`;
2. projected effective dimension is at least 8 and all covariance quantities
   are finite;
3. rotation-control pooled AUROC is at least 0.80 and all five source-wise
   paired median score changes are strictly positive;
4. untouched-real overall FPR is at most 0.05, each source FPR is at most 0.10,
   and every post-predictor calibration LOSO FPR is at most 0.10;
5. source-balanced pooled JPEG95 and resize-0.875 stress FPR are each at most
   0.15. This does not impose or claim a per-source stress guarantee.

Failure stops this fixed bank. Lags, clipping, aggregation, dimension and gates
must not be changed to rescue it. Passing would authorize only a separately
frozen 240-forward real confirmation; it would not authorize GenImage or
Chameleon access.

The rotation control is only the registered independent-pyramid pointwise
cross-scale rotation at strength 0.125 after the complete reconstruction and
gamut path. Passing its AUC gate proves sensitivity to that control, not a
Nyquist or generator-causal mechanism. JPEG95 and resize-0.875 conclusions are
likewise limited to those exact implementations and strengths.

## Access boundary

The pilot may load only hash/fingerprint-verified CIMC raw cache artifacts and
registered real metadata. It must record zero source-image opens/hashes, zero
predictor loads, zero model forwards, and zero fake, GenImage or Chameleon
access. The manifest must hard-reject duplicate content hashes across all
roles. The rank-2/source-envelope and formal CIMC outcomes remain unchanged.
