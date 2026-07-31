# SCPG-v4 Deep GMNQ Quick Pilot

## Scope

This exploratory pilot tested whether a learned detector head improves the
frozen SCPG-v4 conditional high-frequency operator.  The V4 predictor and Q75
preprocessing were unchanged.  The downstream heads used GenImage fake labels,
so the complete detector is **not real-only**; its accurate description is
"real-only pretrained operator plus supervised detector head."

The detector-development subset contains 1,498 images:

- 256 canonical real images;
- 207 fake images from each of VQDM, SDv1.5, Wukong, ADM, GLIDE, and
  Midjourney.

Sampling and training weights balance real versus fake and balance the six fake
generators.  The main validation block contains 128 real and 128 fake images
per generator.  A separate historical confirmation block contains 96 real and
20 fake images per generator.

## Models

The input to the scalar heads is the nine signed GM coordinates and nine signed
NLL coordinates.  The linear and MLP heads also use their squared values.

1. A regularized logistic GMNQ detector fitted on all 1,498 development images.
2. A 78,721-parameter residual MLP over the 36 scalar GMNQ coordinates.
3. An equal fusion of the linear and MLP scores after robust normalization on
   the 256 GenImage training reals.
4. A bounded nonlinear correction on top of the frozen linear score.
5. A spatial CNN over 18 local gain maps of shape `12 x 12`.
6. A nine-token Transformer candidate, rejected during internal development.

## GenImage Results

| Method | Macro-AUROC | Macro-AP | Minimum generator AUROC |
|---|---:|---:|---:|
| Existing SCPG-v4 global GMNQ | 0.8279 | 0.7787 | 0.7505 |
| Logistic GMNQ, 1,498 images | 0.8407 | 0.8023 | 0.7595 |
| Residual MLP | 0.8322 | 0.7891 | 0.7590 |
| Equal linear/MLP fusion | **0.8536** | **0.8085** | **0.7884** |
| Bounded nonlinear correction | 0.8407 | 0.8023 | 0.7596 |
| Spatial gain CNN | 0.8409 | 0.8025 | 0.7598 |
| Spatial/scalar fusion | 0.8497 | 0.8069 | 0.7778 |

On the separate 216-image confirmation block, equal linear/MLP fusion reached
0.8274 AUROC versus 0.8166 for the existing SCPG-v4 global detector.  The gain
therefore persisted but was substantially smaller than on the main validation
block.

## Chameleon Zero-Target-Calibration Result

The frozen historical Chameleon cohort contains 512 real and 512 fake images.
No Chameleon image or label was used to refit the models, normalize scores,
choose fusion weights, select a direction, or choose the fixed GenImage
threshold.

| Method | AUROC | AP | Accuracy at GenImage threshold |
|---|---:|---:|---:|
| Residual MLP | 0.5065 | 0.5352 | 0.5078 |
| Logistic GMNQ, 1,498 images | **0.5583** | **0.5620** | **0.5449** |
| Equal linear/MLP fusion | 0.5318 | 0.5499 | 0.5205 |
| Existing SCPG-v4 global GMNQ | 0.5369 | 0.5414 | - |

The MLP improvement is therefore not source-robust.  The MLP learned a useful
GenImage-specific nonlinear view but reduced performance when fused on
Chameleon.  Increasing the linear detector fit to 1,498 images helped modestly
and is the only deep-pilot change retained as a zero-shot candidate.

This Chameleon block had already been used by earlier SCPG-v4 analysis.  It is
zero-target-calibration for the new model, but it is not a newly sampled,
project-level untouched confirmation block.

## Decision

- Keep the 1,498-image linear GMNQ result as the current robust baseline.
- Keep equal linear/MLP fusion only as a GenImage development candidate.
- Reject the token Transformer, bounded correction, and current spatial CNN.
- Do not claim that the supervised head is real-only.
- The next architectural pilot should remove the 18-scalar bottleneck using a
  differentiable conditional-innovation network, while preventing fake-label
  gradients from rewriting the real-only predictor.

## Reproduction Entry Points

- `run_scpg_v4_deep_gmnq_pilot.py`
- `run_scpg_v4_gmnq_bounded_residual_pilot.py`
- `run_scpg_v4_spatial_gmnq_pilot.py`
- `run_scpg_v4_mlp_chameleon_zero_shot.py`

Runtime outputs are intentionally excluded by `.gitignore` under `outputs/`.
