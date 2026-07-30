# Frozen Phase B protocol v1

Frozen on 2026-07-28, before inspecting any Stage-frequency response.

## Scope

Phase B asks whether output-frequency response families can be stably mapped
to specific stages of one representative neural decoder. It does not test
real-versus-fake discrimination and does not generalize one Stable Diffusion
VAE to every GenImage-Tiny generator.

## Decoder and latent subset

- Decoder: `stabilityai/sd-vae-ft-mse`, repository revision
  `31f26fdeee1355a5c34592e401dd41e45d25a493`.
- Weight SHA-256:
  `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815`.
- Stages: `mid_block` and all four ordered `up_blocks`.
- Latents: posterior modes of four deterministically sampled canonical real
  images from `imagenet_ai_0419_biggan/train/nature`.
- Input resolution: 256×256. Resizing affects only the source of in-distribution
  latents; no dataset detection score is computed in this phase.

## Central-difference probes

For stage activation \(h_j\), the response is

\[
r_j(c,\delta)=
\frac{D(h_j+c\,\mathrm{RMS}(h_j)\delta)
-D(h_j-c\,\mathrm{RMS}(h_j)\delta)}
{2c\,\mathrm{RMS}(h_j)}.
\]

The frozen relative amplitudes are \(10^{-3}\), \(3\times10^{-3}\), and
\(10^{-2}\). Each stage–latent pair receives four unit-RMS localized sinusoidal
probes spanning four deterministic channel fractions, four spatial centers,
four orientations, and phases \(0,\pi/2,\pi,3\pi/2\).

## Frequency family

- Candidate separations: every even bin from 2 through 32 on the original
  64-bin convention.
- Orientations: horizontal, vertical, diagonal, anti-diagonal.
- Each response is Hann-windowed; local Fourier power is averaged over a
  3×3 neighbourhood around the candidate coordinate.
- A candidate is selected for one response when it is in the top 25% of the
  64 candidate values.
- At one epsilon, a stage candidate must be selected in at least 60% of its
  latent–probe responses.
- The final stage family is the intersection across all three epsilons.
- Stability additionally requires the minimum pairwise correlation between
  epsilon-averaged response maps to be at least 0.9.

Phase C is permitted only when a stable stage family intersects the frozen
architecture separations \(\{4,8,16,32\}\). Passing this mapping rule is not
evidence that the decoder caused the dataset-level detection signal.
