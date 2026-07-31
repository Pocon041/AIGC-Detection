# CIMC-D0 v1.1 protocol (frozen)

## Status and scientific question

This document and its registered implementation are **frozen as v1.1 on
2026-07-31**, before any new real-map extraction or fake access.  It replaces
the superseded v1 draft.  The change is forced by two pieces of real evidence:

1. the v1 residual-space counterfactuals were algebraically circular because
   scaling a residual directly writes the desired response into the feature;
2. the P0 retrospective passed its real-source FPR gates but obtained only
   0.5401 GenImage macro-AUROC, so null calibration alone did not identify a
   fake-aligned mechanism.

The revised question is:

> Can physically realizable, detector-independent real-image interventions
> identify a nuisance-orthogonal direction of conditional-innovation change
> that transfers to unseen generators while retaining one fixed real-only
> threshold?

GenImage is development-only.  A new content-disjoint Chameleon-C block is
reserved for one final zero-shot, zero-calibration evaluation.  DDA-COCO is
disabled.  No fake or Chameleon path may be opened, hashed, or parsed before
all real-only gates pass.

## Frozen predictor and affine innovation calibration

For SWT detail band \(b\in\{1,\ldots,9\}\), the frozen V4 predictor supplies

\[
q_b=\frac{H_b-\widehat\mu_b}{\widehat s_b},\qquad \widehat s_b>0.
\]

On `scale_fit`, each source contributes equal total weight.  The Gaussian-NLL
optimal affine correction is

\[
c_b=\frac1S\sum_{s=1}^{S}\mathbb E_s[q_b],
\qquad
a_b^2=\frac1S\sum_{s=1}^{S}\mathbb E_s[(q_b-c_b)^2].
\]

Equivalently,

\[
\widetilde\mu_b=\widehat\mu_b+c_b\widehat s_b,
\qquad
\widetilde s_b=a_b\widehat s_b,
\qquad
z_b=\frac{q_b-c_b}{\max(a_b,10^{-8})}.
\]

On the independent `predictor_gate`, the per-coefficient calibrated-minus-raw
Gaussian NLL difference is

\[
\Delta\ell_b
=\frac12(z_b^2-q_b^2)+\log a_b.
\]

The Gaussian is a working conditional model, not a claim that natural residuals
are exactly Gaussian.  Exact NLL calibration and robust detection features are
therefore reported separately.

## Fixed 19-dimensional conditional-innovation feature

Let \(c=16\), \(A=\sqrt c\), and

\[
m_c=1-2A\phi(A)+2(c-1)[1-\Phi(A)]
=\mathbb E[\min(Z^2,c)],\quad Z\sim\mathcal N(0,1).
\]

All robust-energy coordinates use \(v_b=\min(z_b^2,c)\).  They are called
robust innovation energies, not exact likelihood ratios.

### Nine bandwise robust innovation energies

\[
R_b=\frac12\mathbb E[v_b-m_c],\qquad b=1,\ldots,9.
\]

### Three scale-wise extreme-tail masses

For each scale \(j\), average the three orientations:

\[
U_j=\frac13\sum_o
\left[\Pr(|z_{j,o}|\ge2.5)-2(1-\Phi(2.5))\right].
\]

### Three valid local-energy concentrations

For every band, form a stride-one **valid** \(16\times16\) local mean

\[
E_b(p)=\frac1{256}\sum_{u\in W_p}v_b(u).
\]

No circular wrap or padded boundary coefficient is used.  Then

\[
C_j=\operatorname{median}_o
\left[
Q_{0.90}(\log(10^{-8}+E_{j,o}))
-Q_{0.50}(\log(10^{-8}+E_{j,o}))
\right].
\]

### Two phase-robust adjacent-scale co-location coordinates

For adjacent scales \((j,j+1)\), define

\[
K_{j,j+1}=\operatorname{median}_o
\operatorname{median}_{\delta\in\mathcal A}
\left[
\operatorname{corr}_{\mathrm{valid}(\delta)}
(\log E_{j,o}(p),\log E_{j+1,o}(p))
-\operatorname{corr}_{\mathrm{valid}(\delta)}
(\log E_{j,o}(p),\log E_{j+1,o}(p+\delta))
\right],
\]

with frozen nonzero shifts

\[
\mathcal A={(\pm24,0),(0,\pm24),(\pm24,\pm24)\}.
\]

Every bracketed aligned-minus-shifted difference uses the same valid overlap
for that particular \(\delta\); differences are median-aggregated over the
eight shifts and then over orientations.  This is not a difference between one
full-support aligned correlation and a median shifted correlation.  Undefined
correlations are invalid; they are never replaced with zero.  This
local-energy statistic replaces the phase-unstable single-shift raw
correlation used in CCSIG.  All \(Q_{0.50}\) and \(Q_{0.90}\) calls above use
NumPy's fixed `method="linear"`.

### Two conditional-entropy scale-law coordinates

Let

\[
h_j=\frac13\sum_o\mathbb E[\log\widetilde s_{j,o}].
\]

Retain only

\[
H_{\mathrm{slope}}=\frac{h_1-h_3}{2},
\qquad
H_{\mathrm{curve}}=h_1-2h_2+h_3.
\]

The final order is

\[
\phi(x)=(R_1,\ldots,R_9,U_1,U_2,U_3,C_1,C_2,C_3,
K_{12},K_{23},H_{\mathrm{slope}},H_{\mathrm{curve}})\in\mathbb R^{19}.
\]

## Detector-independent input-domain interventions

All mechanism and benign-nuisance transforms act on the input image (or its
luma) without access to \(\widehat\mu,\widehat s,q,z\).  After reconstruction,
the complete SWT and V4 predictor are rerun.  The default intervention basis is
a reflect-boundary, **undecimated Gaussian--Laplacian perfect-reconstruction
pyramid** different from the detector's SWT.  With \(L_0=x\), registered
low-pass maps \(L_j\), and \(B_j=L_{j-1}-L_j\), the identity
\(x=B_1+B_2+B_3+L_3\) prevents a critically sampled phase grid from being
written into the intervention.  A Haar pyramid may be retained only as a
numerical energy-control implementation and never defines a mechanism ray.
The implementation must verify identity reconstruction at zero strength,
audit period-two checkerboard energy, and prevent value-range artifacts.

For a raw reconstructed response \(d=\widetilde x-x\) on normalized luma
\(x\in[0,1]\), mechanism images use the fixed smooth gamut composition

\[
x'=
\begin{cases}
x+(1-x)\left[1-\exp\left(-d/(1-x+\epsilon)\right)\right],&d\ge0,\\
x-x\left[1-\exp\left(d/(x+\epsilon)\right)\right],&d<0,
\end{cases}
\qquad \epsilon=1/255.
\]

It is identity at \(d=0\), agrees with additive reconstruction to first order
away from the gamut boundary, and always remains in \([0,1]\).  Hard clipping
is forbidden for mechanism-ray fit and gate images.  Both the raw and bounded
responses are audited through their L2 norm-retention and relative-distortion
ratio; the registered band-energy statement applies before gamut composition.

### Candidate mechanism 1: fine-detail loss

In the independent pyramid, multiply finest, middle, and coarse detail levels
by

\[
(1-\lambda,\ 1-\lambda/2,\ 1).
\]

Use \(\lambda=0.35\) on `direction_fit` and the unseen weaker
\(\lambda=0.20\) on `intervention_gate`.

### Candidate mechanism 2: energy-preserving cross-scale rotation

The earlier draft scaled the middle band with the image-global ratio
\(E_f/E_m\).  That ratio changes slightly under a nonperiodic one-pixel
translation and therefore failed the registered phase gate.  The frozen
candidate instead applies the same pointwise orthogonal rotation to the two
undecimated bands:

\[
\begin{bmatrix}B_1'(p)\\B_2'(p)\end{bmatrix}
=
\begin{bmatrix}
\sqrt{1-\lambda}&-\sqrt{\lambda}\\
\sqrt{\lambda}&\sqrt{1-\lambda}
\end{bmatrix}
\begin{bmatrix}B_1(p)\\B_2(p)\end{bmatrix}.
\]

Thus

\[
B_1'(p)^2+B_2'(p)^2=B_1(p)^2+B_2(p)^2
\]

at every spatial location.  The operation is independent of global image
statistics, has no zero-energy-target convention, and commutes with common
translations on the valid support.  The coarse band is unchanged.  Because
the undecimated bands are redundant, no pixel-energy conservation claim is
made.
Use \(\lambda=0.25\) for fitting and \(0.125\) for the gate.

### Fine-detail excess is only a sign sanity check

The inverse-amplitude transform

\[
(1+\lambda,\ 1+\lambda/2,\ 1)
\]

is never admitted as a separate cone ray.  Its paired direction is reported
only to audit whether small suppression and excess perturbations are
approximately opposite.

Residual-space transforms remain permissible only as unit-test positive
controls and cannot identify or validate a mechanism ray.

## Benign post-processing nuisance tangent

On `reference_fit`, independently apply JPEG quality 95 and bicubic
downsample-upsample with scale 0.875, rerun the full predictor, and obtain
paired feature deltas.  These transformations use real images only.  Their
equal-source directions form a benign post-processing nuisance span.  JPEG 75
is report-only stress and cannot be used to tune the representation.

If a candidate mechanism is nearly contained in this nuisance span, it is not
identifiable as a generator-specific signal.  The branch is rejected rather
than recovering it by changing thresholds after seeing fake data.

## Null geometry, nuisance removal, and cone-GLRT

On original `reference_fit` features:

1. fit a source-balanced coordinate median and \(1.4826\times\)MAD scale;
2. robust-standardize and clip coordinates to \([-8,8]\);
3. subtract each source center and fit a pooled within-source Ledoit-Wolf
   covariance \(\Sigma_w\);
4. form \(W=\Sigma_w^{-1/2}\) in FP64;
5. in whitened space, span the four-or-fewer centered source means together
   with the registered benign-nuisance directions;
6. let \(U\) be an orthonormal basis and \(P=I-UU^\top\).

Let the equal-source pooled whitened real center be

\[
\mu_0=\frac1S\sum_s\mathbb E_s[W\bar\phi(x)].
\]

The deployed representation is

\[
y(x)=P\left(W\bar\phi(x)-\mu_0\right),
\]

where \(\bar\phi\) is the frozen robust-standardized feature.  Candidate
mechanism paired deltas cancel the common center and therefore pass through
\(PW\Delta\bar\phi\), without subtracting \(\mu_0\) a second time.  Per-source
median paired deltas are unit-normalized before equal-source averaging.

A candidate ray is admitted using only its real-only stability and
intervention gates.  At least one ray must be admitted.  If both are admitted,
their Gram condition and effective rank are reported.  With admitted unit rays
as columns of \(D\), compute

\[
\widehat\alpha=\arg\min_{\alpha\ge0}\|y-D\alpha\|_2^2,
\]

\[
T_{\mathrm{CIMC}}
=\|y\|_2^2-\|y-D\widehat\alpha\|_2^2
=\|\Pi_{\operatorname{cone}(D)}y\|_2^2.
\]

The NNLS coefficient sum, maximum coefficient, and residual norm are audit
quantities only and are not detection scores.

## Fixed data roles

The identity-audited CITS real manifest is used only as a path/content registry.
Within each of ImageNet, COCO-train, LSUN, Flickr2K-HR, and DIV2K-train-HR:

| Parent role | Revised role | Images/source |
|---|---:|---:|
| predictor_gate | predictor_gate | 32 |
| density_reference ranks 0:64 | scale_fit | 64 |
| density_reference ranks 64:128 | direction_fit | 64 |
| density_reference ranks 128:160 | intervention_gate | 32 |
| patch_calibration | reference_fit | 80 |
| threshold_calibration | threshold_calibration | 56 |
| heldout_gate | heldout_real_gate | 56 |

An original image and every intervention or nuisance variant remain in the
same role.  Roles must be path-, SHA256-, and pHash-disjoint.  The ImageNet
LOSO fold is explicitly called **post-predictor calibration LOSO**, because the
frozen V4 predictor was trained on registered ImageNet-real images even though
all listed evaluation contents are disjoint from its fit split.

## Real-only gates before fake access

1. **Predictor and affine calibration.** Conditional MSE improves over the
   registered marginal predictor in every source-band cell; scales are finite
   and positive.  On `predictor_gate`, the source-balanced bootstrap 95% upper
   CI of macro calibrated-minus-raw NLL is below zero.  The bootstrap uses
   2000 draws with replacement of images independently within each source,
   averages the five source means with equal weight, and reports the two-sided
   percentile interval at `[0.025,0.975]` using NumPy `method="linear"`; the
   frozen seed is `2026073101` and the strict decision is upper endpoint `< 0`.
2. **Numerics and locality.** Identity pyramid reconstruction max error is at
   most \(10^{-10}\) in FP64; invalid feature rate and hard-clipping fraction
   are zero; on the hash-locked deterministic synthetic natural-style audit,
   the registered period-two checkerboard maximum is below 0.03.  Natural-image
   period-two response values are reported but are not a blocker because real
   textures may legitimately contain Nyquist energy.  For both candidate
   mechanisms, one-pixel translation-phase relative L2 error is below
   \(2\times10^{-12}\).
   For each candidate mechanism and for its registered fit and gate strengths
   **independently**, source-balanced median bounded/raw response-norm retention
   is at least 0.85 and the source-balanced 95th percentile relative response
   distortion is at most 0.40; strengths may not be pooled to average away a
   failure.  Score Spearman correlation between
   original maps and a common valid eight-pixel center crop is at least 0.90.
3. **Candidate-ray stability.** Each admitted ray retains at least 25% norm
   after nuisance removal, has minimum cross-source direction cosine at least
   0.50, and does not have squared projection above 0.90 onto the benign
   nuisance span.  For two admitted rays, Gram condition is at most 100 and
   effective rank is at least 1.25.  Fine-excess versus fine-loss cosine is
   reported but is not a selection variable.
4. **Held-apart real intervention sensitivity.** Each admitted ray achieves
   AUROC at least 0.80 for original versus its reserved weaker intervention,
   and every source has positive paired median score change.  Candidate rays
   that fail are excluded by this predeclared real-only rule; at least one must
   remain.
5. **Fixed threshold.** For each source, take the empirical 95th percentile
   (`method="higher"`) on `threshold_calibration`; deploy their maximum
   \(\tau\).  The frozen decision is anomalous iff \(T_{\mathrm{CIMC}}>\tau\);
   exact ties are normal.  The same strict comparison is used for every FPR
   and TPR report.
6. **Untouched real gate.** On `heldout_real_gate`, source-balanced overall FPR
   is at most 0.05 and every source FPR is at most 0.10.  Wilson intervals are
   always reported.
7. **Complete post-predictor calibration LOSO.** For every held-out source,
   refit affine calibration, robust statistics, within-source covariance,
   source/nuisance span, mechanism rays, and threshold using the other four
   sources only.  Held-out-source FPR must be at most 0.10.
8. **Benign stress.** With the unchanged threshold, JPEG95 and 0.875
   resize-roundtrip heldout-real FPR are each at most 0.15.  JPEG75 is reported
   as a nonblocking severe-stress audit.

The current 56 heldout images per source make these gates a D0 pilot rather
than a population-level 5% coverage proof.  Passing D0 authorizes GenImage
development evaluation; it does not establish open-world FPR coverage.

## Downstream order and claim boundary

Only after all eight real-only gates pass:

1. open the registered six-generator GenImage development block;
2. report overall, macro, minimum-generator and per-generator AUROC plus fixed-
   threshold FPR/TPR;
3. compare the mechanism score with the already frozen analytic `S_tail` score;
   any fusion rule must be specified from real-only calibration/intervention
   data before its GenImage values are read;
4. use GenImage outcomes only to design a separately named successor;
5. after the final successor is frozen, construct and evaluate one new
   Chameleon-C block with the internal threshold unchanged and no target-real
   recalibration.

Allowed claim: a strict real-only pilot of physically realizable
conditional-innovation mechanism directions after explicit source and benign
post-processing nuisance removal.  Disallowed claims: exact Gaussian natural
residuals, guaranteed Nyquist detectability, Chameleon coverage guarantees, or
fresh confirmation from historical Chameleon A/B.

This runner freezes and evaluates the real-only CIMC operator only.  It has no
authorized fake or Chameleon metadata path, even after a PASS.  Raw GenImage
evaluation, the registered `S_tail` comparison, and any predeclared fusion
require a separately named, hash-locked downstream executor and are not
implemented or silently approximated by `run_realonly_cimc_d0_v1_1.py`.
