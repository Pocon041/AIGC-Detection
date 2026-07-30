# Operator redesign literature audit — 2026-07-30

This file preserves the primary-source results used to motivate the next
conditional residual operator. It is a design audit, not evidence that the
local implementation inherits the cited methods' reported performance.

## Primary sources

1. Li et al., *Spectral Tail Auxiliary Learning for AI-Generated Image
   Detection*, arXiv:2605.22751, 2026.
   https://arxiv.org/abs/2605.22751

   The paper reports that generated-image spectra need not differ by a uniform
   high-frequency increase or decrease. Its proposed recurring signal is a
   deviation from the natural-image power-law in the ultra-high-frequency
   tail. The method uses radial spectrum and local DCT statistics as
   training-time auxiliary supervision. This motivates retaining signed
   spectral-tail shape rather than reducing frequency content to total energy.

2. Zheng et al., *Breaking Semantic Artifacts for Generalized AI-generated
   Image Detection*, NeurIPS 2024.
   https://proceedings.neurips.cc/paper_files/paper/2024/hash/6dddcff5b115b40c998a08fbd1cea4d7-Abstract-Conference.html

   The paper demonstrates cross-scene failures and attributes part of them to
   semantic shortcuts. Patch shuffling and patch-based learning improve
   open-world results. This supports using local residual-field statistics
   whose spatial support is smaller than semantic objects.

3. Dzanic, Shah, and Witherden, *Fourier Spectrum Discrepancies in Deep
   Network Generated Images*, NeurIPS 2020.
   https://proceedings.neurips.cc/paper_files/paper/2020/hash/1f8d87e1161af68b81bace188a1ec624-Abstract.html

   The paper establishes that high-frequency spectral discrepancies can
   transfer across several GAN/VAE architectures, while also showing strong
   sensitivity to compression, cropping, and resolution reduction. The local
   protocol therefore retains the common-Q75 control and does not treat raw
   spectra as a codec-independent causal signature.

4. Cai et al., *Towards Generalizable Detector for Generated Image*, NeurIPS
   2025 OpenReview page.
   https://openreview.net/forum?id=MeawZGFIcT

   This work frames generated-image detection as natural-image OOD detection.
   It motivates keeping a real-only two-sided branch instead of relying only
   on a supervised fake direction.

5. Zhou et al., *Breaking Latent Prior Bias in Detectors for Generalizable
   AIGC Image Detection*, NeurIPS 2025.
   https://proceedings.neurips.cc/paper_files/paper/2025/hash/2c2be72635379ec8600eea13df4743e3-Abstract-Conference.html

   The paper identifies generator-specific latent-prior shortcuts as a
   generalization failure mode. This supports environment-level validation and
   worst-generator reporting rather than selecting by pooled accuracy.

## Local synthesis

The new pilot does not copy an external architecture. It combines three
constraints supported by the local experiments and the sources above:

- preserve a real-only, two-sided anomaly branch;
- operate on local conditional innovations rather than semantic RGB features;
- keep explicit spectral-tail shape under a common codec control.

The novel local object is the standardized innovation field

\[
r_k(u)=\frac{H_k(u)-\widehat\mu_k(L)(u)}
{\widehat s_k(L)(u)}.
\]

The redesign represents each image with local log-energy envelopes,
cross-subband envelope correlations, signed spatial correlations, dependence
of local innovation energy on low-frequency gradient and predicted scale, and
the controlled radial spectral tail. All claims remain empirical until they
pass untouched GenImage, DDA, and new Chameleon evaluations.
