# Variational residual operator audit

## Question

The variational pilot tests whether a latent conditional distribution can
model structure that remains after the frozen V3 predictor:

\[
R=\frac{H-\mu_{\mathrm{V3}}(L)}{s_{\mathrm{V3}}(L)}.
\]

The model uses a conditional prior, an inference posterior, and a residual
decoder:

\[
p_\theta(z\mid L),\qquad
q_\phi(z\mid L,R),\qquad
p_\theta(R\mid L,z).
\]

No raw ELBO or raw likelihood was approved as an OOD score. A later detector
would have used real-calibrated typicality of the per-subband KL and
reconstruction terms, but only after the conditional prior passed a
real-only gate.

## Architecture controls

Both pilots use a full-resolution, translation-equivariant local CNN with
two latent channels. There is no downsampling, transpose convolution,
coordinate channel, tiled inference, or fixed patch latent grid. A
10-pixel safe margin equals the posterior-to-decoder receptive-field
radius. These controls prevent the earlier patch-phase and padding
artifacts from being reintroduced.

## VI-0: under-regularized pilot

Protocol: `vi0_protocol.json`

The first pilot used \(\beta=0.05\), KL warm-up, and free bits. It trained
on 128 real images and was evaluated on 64 real images. It read no fake
images.

Results:

- posterior-mean NLL: \(-0.1360\);
- prior-mean NLL: \(21.6481\);
- posterior improvement 95% CI: \([16.5495,27.6887]\);
- KL by latent channel: \(0.7470,1.3535\);
- decoder scale modulo-4 range: \(0.2663\%\);
- decoder mean-energy modulo-4 range: \(1.2072\%\);
- one-scale coverage: \(76.8409\%\), above the frozen \(76\%\) ceiling.

Although the posterior reconstructed the residual, the enormous
prior/posterior gap showed that this behaved as a local stochastic
autoencoder rather than a useful conditional generative model. The frozen
gate failed and no fake image was read.

## VI-0b: principled ELBO repair

Protocol: `vi0b_protocol.json`

VI-0b restored \(\beta=1\) and replaced latent-mean calibration with
eight-sample prior and posterior predictive-mixture audits. Model
selection used the development split. The final real-only gate used 64
new real images selected outside every frozen D0 split; these images were
not read until training was frozen.

Final-gate results:

| Quantity | Result |
|---|---:|
| standard-normal residual NLL | 1.355618 |
| prior predictive NLL | 1.288462 |
| posterior predictive NLL | 0.461463 |
| prior gain over standard, 95% CI | [-0.058741, 0.185001] |
| posterior gain over prior, 95% CI | [0.699089, 0.973073] |
| KL channel 1 / 2 | 0.048660 / 0.043805 |
| predictive \(E[r^2]\) | 0.659479 |
| predictive coverage \(|r|\le1\) | 77.7515% |
| predictive coverage \(|r|\le2\) | 98.7384% |
| predictive scale modulo-4 range | 0.1675% |
| predictive mean-energy modulo-4 range | 0.1660% |

The posterior is active and artifact-free, but the conditional prior does
not beat the standard residual model with a strictly positive lower
confidence bound. The predictive mixture is also over-dispersed.

The correct interpretation is:

\[
\boxed{
\text{Variational posterior established; conditional variational prior
not established.}
}
\]

Therefore VI typicality fitting and fake testing were not authorized.
This is not evidence that variational inference is universally unsuitable;
it shows that the current low-frequency context does not predict the
remaining stochastic residual strongly enough to justify this operator.

## Deterministic comparator

The disjoint CPG v1 confirmation provides the appropriate simpler
baseline:

| Score | Primary macro AUROC | 95% CI |
|---|---:|---:|
| \(T_{\mathrm{GM}}\) | 0.7161 | [0.6648, 0.7653] |
| \(T_{\mathrm{GMN}}\), frozen primary | 0.6762 | [0.6242, 0.7271] |

The frozen primary passed all three CPG gates, with 9/9 leave-one-subband
out macro AUROCs above 0.5 and no overlap with the prior CRW test block.
The simpler gain-only ablation was stronger than the gain-plus-NLL score.

## Decision

For the current project, retain CPG as the main candidate and record
VI-0/VI-0b as real-only negative mechanism audits. Do not inspect the
reserved third fake block for VI. A future variational attempt requires a
materially different source of context or latent structure, not another
post-gate adjustment of \(\beta\), coverage bounds, or score direction.

