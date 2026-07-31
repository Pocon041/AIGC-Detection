# LCID8 frozen mean-only real gate v1

LCID8 tests a deliberately narrower claim than N1. N1 remains a failed
conditional-density gate because its predicted scale tail failed. LCID8 reads
the frozen N1 standardizer and the `N`/`F` location networks only. It calls
`mean_network` directly; `scale_network`, predicted sigma, and the model's full
forward method are forbidden.

For each native 256x256 luma image, dense stride-1 level-1 Haar tokens restore
the mean residual field

\[
e\in\mathbb R^{4\times128\times128\times3},\qquad
e=\widetilde n-\mu_F(\widetilde r,\widetilde n_{-t}).
\]

Dense stride 1 is necessary: a pre-freeze fresh-real audit showed that stride 2
is not closed under one-pixel translations, whereas dense all-origin tokens are.
The frozen 8x8 residual-lattice window therefore has approximately 16x16 pixel
physical support; the earlier approximately 32-pixel stride-2 interpretation is
discarded.

For every origin, target and circular-forward 8x8 window, let

\[
M=\max_k|e_k|.
\]

Nonfinite input is a hard failure. Only exact `M == 0` is invalid; that window
gets `c=0` and remains in the fixed denominator. Otherwise,

\[
r_k=|e_k|/M,\qquad p_k=\frac{r_k^2}{\sum_jr_j^2},\qquad
c=\frac{\log64+\sum_{p_k>0}p_k\log p_k}{\log64}.
\]

The image score is the equal mean of all 196,608 window concentrations. Higher
concentration is the frozen anomaly direction. A mandatory numerical preflight
verifies nonzero amplitude, sign and within-window permutation invariance and
the monotonicity of renormalized `p**gamma` for gamma 0.5, 1 and 2.

The conditional gate uses 32 fresh real images from each of five sources. Both
`MSE_N-MSE_F` and deterministic within-image range-shuffle `MSE-MSE_F` must have
positive source means and positive source-stratified image-bootstrap lower 95%
bounds. Only then do 320 disjoint real images fit the score median/MAD and a
further 320 fit the 305th order-statistic upper conformal threshold. Ties equal
to the threshold are non-anomalous.

The untouched internal 320-real holdout must satisfy pooled FPR <=7.5%, exact
one-sided Clopper-Pearson upper 95% <=10%, macro-source FPR <=7.5%, and
worst-source FPR <=12.5%. The fixed threshold must give <=10% FPR on all 100
DIV2K-valid external reals. Q75 and fixed-grid luma Haar detail-half views use
all internal holdouts and may neither recalibrate nor refit; each needs <=10%
FPR and absolute paired median z shift <=0.25. Translation is an algebraic
audit on a fixed hash-selected 8 images/source for shifts `(1,0)`, `(0,1)` and
`(1,1)`, with raw-score error <=1e-6.

The Haar intervention uses fixed origin `(0,0)`. For each luma 2x2 block,
orthonormal Haar range is unchanged, all three details are multiplied by 0.5,
and pixels are reconstructed without quantization or clipping; equivalently,
`x' = 0.5*x + 0.5*block_mean`. It is a fixed-grid detail attenuation stress,
not an all-origin pure-null intervention.

The candidate idea followed earlier fake-informed exploration, so this is not a
pristine discovery claim. Nevertheless, this gate's checkpoint choice is
already frozen and real-trained, and its direction, mechanism gate, score fit,
calibration, threshold and decisions read only registered real images. A PASS
does not access or automatically unlock fake or Chameleon data; it only permits
drafting a separate frozen protocol.

On the local EIT environment (`RTX 4060 Laptop`, 7.996 GiB), one warmed dense
score took 0.460 seconds and peaked at 159.48 MiB allocated CUDA memory. The
complete gate is estimated at 16--20 minutes. Every expensive real-image stage
has an atomic content- and protocol-bound cache; explicit `--resume` accepts
only an interrupted lock with matching protocol/checkpoint identities and no
final decision artifact.
