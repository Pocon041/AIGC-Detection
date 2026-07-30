# Conditional Predictability Gap validation audit

## Research claim

CPG tests whether a frozen real-only conditional predictor exposes a
systematic difference between natural and generated images:

\[
G_{\mathrm{MSE}}
=
\log
\frac{\operatorname{MSE}_{\mathrm{cond}}+\epsilon}
{\operatorname{MSE}_{\mathrm{uncond}}+\epsilon}.
\]

The anomaly score \(T_{\mathrm{GM}}\) measures how atypical this
per-subband gain vector is relative to real calibration images. The
strong claim under examination was that multirate information loss in
generative decoders creates a broadly detectable conditional
predictability gap.

## Evidence sequence

| Experiment | Primary setting | \(T_{\mathrm{GM}}\) AUROC | 95% CI | Gate |
|---|---|---:|---:|---|
| GenImage disjoint confirmation | ImageNet-domain generators | 0.7161 | [0.6648, 0.7653] | pass |
| GenImage JPEG-history control | history-matched Q75, primary macro | 0.6559 | [0.6105, 0.7005] | pass |
| External LSUN zero-shot | LSUN-bedroom / ADM, both JPEG | 0.5755 | [0.4947, 0.6541] | fail |
| External normal-geometry adaptation | 50 LSUN real calibration images | 0.5792 | [0.4850, 0.6750] | fail |
| LSUN-target-normal V3/CPG | independent LSUN test, history-matched Q75 | 0.5378 | [0.4659, 0.6066] | fail |

No score direction was flipped.

## Codec-history intervention

The GenImage experiment controlled the dominant observed file-history
confound. Each selected generated PNG was first compressed using its
paired real JPEG's quantization tables, chroma subsampling, and
center-crop \(8\times8\) grid phase. Both labels were then compressed at
JPEG quality 75 with 4:2:0 subsampling.

The primary macro AUROC decreased from 0.6680 under native input to
0.6559 under history matching. The paired difference CI was:

\[
[-0.0192,-0.0053],
\]

which passed the pre-specified \(-0.05\) non-inferiority margin. All
three primary generators remained above 0.60 and all nine
leave-one-subband-out results remained above 0.5.

This rules out the simple explanation that the GenImage CPG result is
only a JPEG-real versus PNG-fake classifier. It does not eliminate
semantic, source, or generator-specific confounding.

## External LSUN zero-shot result

The external validation used a local raw-image subset associated with
the DIRE/DiffusionForensics project:

- natural LSUN-bedroom images;
- ADM-generated LSUN-bedroom images;
- 100 real and 100 fake images;
- identical real pixels across conditions;
- identical fake identities stored as PNG and JPEG.

Using the frozen ImageNet-real CPG geometry, the codec-balanced JPEG
condition achieved:

\[
\operatorname{AUROC}=0.5755,
\qquad
\mathrm{CI}_{95\%}=[0.4947,0.6541].
\]

Changing only the fake container from PNG to JPEG changed AUROC by
\(-0.0044\), with paired CI \([-0.0073,-0.0021]\). The external failure
therefore was not caused by that container intervention.

Using 50 external real images to refit the normal-score geometry did not
rescue performance:

\[
\operatorname{AUROC}=0.5792,
\qquad
\mathrm{CI}_{95\%}=[0.4850,0.6750].
\]

Threshold recalibration produced 10% real FPR and 9% fake TPR, which has
no useful operating point.

## Target-normal predictor test

To distinguish operator failure from predictor domain shift, a new V3
predictor was trained using only LSUN-bedroom real images. It read no
fake training image and passed every real-only gate:

- conditional-mean relative MSE gain: 55.43%;
- component correlation: 0.7449;
- NLL delta: \(-0.3357\);
- NLL-delta 95% CI: \([-0.3534,-0.3197]\);
- modulo-4 scale phase range: 0.0399%.

Thus a strong, artifact-free LSUN conditional predictor was established.
Nevertheless, on a separate LSUN test split:

| Condition | \(T_{\mathrm{GM}}\) | 95% CI | \(T_{\mathrm{GMN}}\) |
|---|---:|---:|---:|
| native | 0.5407 | [0.4694, 0.6093] | 0.5635 |
| history-matched Q75 | 0.5378 | [0.4659, 0.6066] | 0.5618 |

At a conformal threshold with 1.56% real FPR, fake TPR was only 7.03%.

## Scientific interpretation

The experiments support:

\[
\boxed{
\text{Natural-image low-to-high frequency conditional structure is
learnable.}
}
\]

They do not support:

\[
\boxed{
\text{Generated images universally exhibit a detectable CPG anomaly.}
}
\]

Nyquist constraints and multirate information loss remain valid
mechanistic facts, but they do not imply that the final image must retain
a unique, directionally consistent CPG signature. A decoder may compensate
for lost intermediate frequencies statistically, and natural imaging,
resampling, and compression also alter high-frequency degrees of freedom.
The current scalar gain operator does not isolate a necessary generative
signature.

## Final decision

\[
\boxed{\text{CPG universal-detector route: NO-GO}}
\]

CPG may remain a source-specific auxiliary feature or a diagnostic
measurement, but the current evidence does not justify D1, classifier
expansion, score tuning, or claims of broad generative-model detection.
Further work requires a different invariant or an explicit paired
decoder intervention—not another threshold, score-direction, or
subband-selection adjustment on these datasets.

