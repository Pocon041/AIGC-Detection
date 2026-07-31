# CIMC-D0 v1 protocol (superseded implementation draft)

> Superseded before lock by `CIMC_D0_PROTOCOL_V1_1.md`.  The independent
> review and the P0 retrospective showed that residual-space interventions,
> circular wrap statistics, and separate suppression/excess rays are not
> identifiable mechanism evidence.  This file is retained only as an audit
> trail and must not be executed as a frozen protocol.

## Scientific question

Can a detector trained with real images only identify a small family of
mechanistically meaningful violations of the natural conditional innovation
law, while keeping one fixed threshold across unseen image sources?

This pilot is exploratory on GenImage and confirmatory only on a later,
previously unused Chameleon block.  DDA-COCO is out of scope.  No fake or
Chameleon file may be opened while the real-only gate is being constructed or
evaluated.

## Conditional innovation

For SWT detail band (b\in\{1,\ldots,9\}), the frozen V4 predictor supplies

\[
  p(H_b\mid L_b)=\mathcal N(\widehat\mu_b,\widehat s_b^2),
  \qquad
  q_b=\frac{H_b-\widehat\mu_b}{\widehat s_b}.
\]

A held-apart, source-balanced real split fits one scalar center (c_b) and one
scalar scale (a_b) for each band.  With clipping used only in the fitting
moment,

\[
  c_b=\operatorname{median}(q_b),\qquad
  a_b^2=\frac1S\sum_{s=1}^{S}
  \mathbb E_{x\sim s,p}
  \left[\min\{(q_b-c_b)^2,16\}\right],
\]

and the calibrated innovation is

\[
  r_b=\frac{q_b-c_b}{\max(a_b,10^{-8})}.
\]

The Gaussian negative-log-likelihood minus its own conditional entropy is

\[
  g_b
  =-\log p(H_b\mid L_b)-\mathcal H[p(H_b\mid L_b)]
  =\frac12(r_b^2-1).
\]

Thus the predicted content-dependent scale term cancels.  The bounded version
must, however, subtract the bounded Gaussian expectation rather than one.  For

\[
  c=16,\qquad a=\sqrt c,
\]

define

\[
  m_c
  =\mathbb E[\min(Z^2,c)]
  =1-2a\phi(a)+2(c-1)[1-\Phi(a)],
  \qquad Z\sim\mathcal N(0,1).
\]

The implementation uses

\[
  \widetilde g_b=\frac12(\min\{r_b^2,c\}-m_c)
\]

to bound isolated numerical or compression outliers while remaining centered
under the clipped Gaussian null.

## Fixed 24-dimensional scale-law spectrum

The raw per-band observations are deliberately not treated as unrelated
coordinates.  For each of the nine bands first compute three
translation-invariant quantities:

1. mean entropy-centered surprise \(\mathbb E[\widetilde g_b]\);
2. excess tail mass
   \(\Pr(|r_b|\geq2)-\Pr(|Z|\geq2)\);
3. dense local-energy concentration: the 0.90 quantile minus the median of a
   circular 16-by-16 moving average of \(\min(r_b^2,16)\).

For each family and each orientation \(o\in\{D,H,V\}\), replace the three raw
levels \(A_{j1,o},A_{j2,o},A_{j3,o}\) by

\[
  \beta_o=\frac{A_{j1,o}-A_{j3,o}}2,
  \qquad
  \kappa_o=A_{j1,o}-2A_{j2,o}+A_{j3,o}.
\]

This produces \(3\times3\times2=18\) slope/curvature coordinates and removes
the common scale intercept that dominated earlier absolute-energy operators.

The final six coordinates are adjacent-scale shared-innovation excesses.  For
each orientation and each pair
\((j1,j2),(j2,j3)\), compute the aligned normalized covariance minus the mean
normalized covariance under the four frozen relative circular shifts

\[
  (31,47),\ (47,31),\ (-31,47),\ (31,-47).
\]

All spatial statistics use every valid coefficient, circular operations, and
no stride phase.  A common circular translation of all nine maps must leave the
24-vector invariant to \(10^{-10}\) in FP64.

## Real-only counterfactual mechanism rays

The detection direction is not estimated from fake images.  Three registered
counterfactuals are applied directly to calibrated real innovations:

### Fine-scale deficiency

At strength \(\lambda\), multiply levels \((j1,j2,j3)\) by

\[
  (1-\lambda,\ 1-\lambda/2,\ 1).
\]

The fitted ray uses \(\lambda=0.5\); \(\lambda=0.25\) is reserved for the
intervention gate.

### Fine-scale excess

At strength \(\lambda\), multiply levels by

\[
  (1+\lambda,\ 1+\lambda/2,\ 1).
\]

The fitted ray uses \(\lambda=0.5\); \(\lambda=0.25\) is reserved for the
intervention gate.

### Cross-scale transport

Preserve every band's marginal distribution and within-band spatial structure,
but circularly translate all orientations of level j1 by \((17,29)\), leave j2
fixed, and translate level j3 by \((-23,11)\).  The intervention gate uses the
unseen registered transport \((11,19),(0,0),(-17,7)\).

For each source and mechanism, take the median paired feature difference over
`direction_fit` images.  Source directions are normalized before equal-source
averaging, so image count or effect magnitude in one source cannot dominate the
ray.

## Source nuisance removal and reference geometry

The `reference_fit` split supplies a coordinate median and MAD scale.  After
robust standardization and clipping to \([-8,8]\), form the five source-center
vectors.  Remove their complete centered span (rank at most four), then fit a
Ledoit-Wolf covariance on the projected real features and whiten in FP64.

Every mechanism ray is passed through the same robust transform, nuisance
projection, and whitening.  No source identity is needed at test time.

Let the whitened ray matrix be (D=[d_1,d_2,d_3]\).  For a whitened test feature
\(z\), the primary score is the exact nonnegative-cone projection

\[
  \widehat\alpha
  =\arg\min_{\alpha\geq0}\|z-D\alpha\|_2^2,
  \qquad
  T_{\mathrm{CIMC}}(x)=\|D\widehat\alpha\|_2^2.
\]

This is a composite-alternative GLRT surrogate.  It is deliberately not a
full-space one-class distance.

## Frozen data roles

The already identity-audited CITS real manifest is reused only as a path and
content registry.  Its roles map to CIMC as follows, independently within each
of ImageNet, COCO-train, LSUN, Flickr2K-HR, and DIV2K-train-HR:

| Parent role | CIMC role | Images/source |
|---|---:|---:|
| predictor_gate | predictor_gate | 32 |
| density_reference, first 64 by selection order | scale_fit | 64 |
| density_reference, next 64 | direction_fit | 64 |
| density_reference, final 32 | intervention_gate | 32 |
| patch_calibration | reference_fit | 80 |
| threshold_calibration | threshold_calibration | 56 |
| heldout_gate | heldout_real_gate | 56 |

All roles must be path-, SHA256-, and pHash-disjoint under the parent audit.
The V4 predictor's train/validation images remain excluded from every ImageNet
role except that the frozen predictor itself is allowed to have been trained on
its registered real-only split.

## Gates before fake access

1. **Predictor:** conditional MSE is below the checkpoint marginal-mean MSE for
   all 45 source-band cells; all outputs are finite and positive-scale.
2. **Numerics/invariance:** invalid rate is zero; maximum common-translation
   feature error is at most \(10^{-10}\).
3. **Mechanism stability:** after nuisance removal and whitening, each ray keeps
   at least 25% of its pre-removal norm and has minimum pairwise source-direction
   cosine at least 0.50.
4. **Held-apart intervention sensitivity:** on `intervention_gate`, original
   versus the reserved weaker/unseen intervention has AUROC at least 0.80 for
   each of the three mechanisms, and every source has positive paired median
   score change.
5. **Fixed real threshold:** take the maximum of the five source-specific
   empirical 95th percentiles (`method="higher"`) on
   `threshold_calibration`.  On `heldout_real_gate`, the source-balanced overall
   FPR must be at most 0.05, each source FPR at most 0.10, and each leave-one-
   source-out FPR at most 0.10.

Failure of any gate stops the frozen D0 implementation before opening, hashing,
or parsing any fake or Chameleon path.  A failed D0 may inform a separately
named protocol, but its thresholds or definitions may not be changed in place.

## Downstream order and claim boundary

After all real-only gates pass:

1. evaluate the fixed score on the registered six-generator GenImage
   development block and report overall, macro, minimum-generator AUROC, TPR at
   the fixed threshold, and per-generator values;
2. use GenImage only for exploratory diagnosis or for designing a separately
   frozen successor;
3. only after a final successor is frozen, construct a content-hash-disjoint
   Chameleon block that excludes every historical A/B and development artifact;
4. evaluate Chameleon once, with the exact internal-real threshold and no
   Chameleon real calibration.

The allowed claim is a real-only conditional-innovation mechanism-cone pilot
with a fixed threshold across the five registered real sources.  It is not a
claim that Nyquist loss alone guarantees detectability, that the V4 Gaussian is
the true natural-image distribution, or that historical Chameleon A/B results
are fresh confirmation.
