# Frozen Phase C protocol v1

Frozen before reading any Phase C intervention-test result.

Phase C tests whether acute suppression of spectral imaging in a real
upsampling path selectively reduces its Phase-B-mapped cyclic-frequency
family. It does not test universal detector performance.

## Independent data units

- The four Phase B mapping latents are excluded.
- Twenty-four baseline-discovery latents fit every robust center/scale, choose
  the common intervention strength, and fit output PSD-matched controls.
- Forty-eight disjoint intervention-test latents are used only for the final
  paired endpoints.
- All images come from the canonical real source, are encoded at 256×256, and
  decoded by the frozen `sd-vae-ft-mse` VAE.
- Sixteen output pixels per edge are removed before signal statistics to
  exclude padding-boundary effects.

## Acute anti-imaging intervention

The fixed depthwise filter is inserted after nearest interpolation and before
the learned convolution by filtering the input of `upsampler.conv`.

\[
h=\frac1{16}
\begin{bmatrix}
1&2&1\\2&4&2\\1&2&1
\end{bmatrix},\qquad
h_\lambda=(1-\lambda)\delta+\lambda h.
\]

Reflection padding, `groups=C`, unit DC gain, and unchanged feature-map size
are mandatory. The common \(\lambda\) for up1 and up2 is the largest of
\(\{0.25,0.5,0.75,1\}\) whose discovery-set median PSNR is at least 30 dB and
median LPIPS is at most 0.05 for both stages.

## Primary endpoints

Each cyclic feature is independently transformed using baseline-discovery
median and \(1.4826\,\mathrm{MAD}\), then aggregated:

\[
T_1=\operatorname{mean}(Z_{16,\mathrm{anti}},Z_{16,y}),\quad
C_1=\operatorname{mean}(Z_{14,\mathrm{anti}},Z_{18,\mathrm{anti}},
Z_{14,y},Z_{18,y}),
\]

\[
T_2=Z_{16,y},\qquad
C_2=\operatorname{mean}(Z_{14,y},Z_{18,y}).
\]

For each independent test latent,

\[
\Delta_{\mathrm{sel},i}^{(j)}
=
[T_j(y_i^{(0)})-T_j(y_i^{(j)})]
-
[C_j(y_i^{(0)})-C_j(y_i^{(j)})].
\]

The primary estimand is its median. We report a paired bootstrap two-sided
95% interval and a one-sided sign-flip test, with Holm correction across the
two primary stages.

## Output PSD-matched control

For each primary stage, a depthwise output-domain binomial blend is selected
on discovery latents from the frozen grid to minimize robust-standardized MSE
between the six-dimensional PSD change caused by stage AA and output filtering.
No test output is used in this fit.

## Go rule

A primary stage passes only if all conditions hold:

1. Holm-adjusted one-sided \(p<0.05\);
2. the paired-bootstrap interval lower bound is above zero;
3. at least 60% of test latents have positive selectivity;
4. median test PSNR is at least 30 dB and LPIPS at most 0.05;
5. the bootstrap interval for stage selectivity minus its PSD-matched output
   control also has a lower bound above zero.

Only a passing up1 or up2 authorizes matched decoder training. `sep32_y`,
up3 block filtering, and all-upsample filtering are secondary and cannot
rescue a failed primary result. Polyphase MAE remains frozen.
