# SRN level-1 aggregation third-block protocol v1

This is a one-shot, within-GenImage exploratory screen. The N1 range-aware
Student-t `F` checkpoint is frozen and is never retrained. A fresh registered
real-only `score_fit` split (64 images from each of five sources) fixes a pooled
median and `1.4826022185 * MAD` for each already direction-frozen score. Target
images cannot alter any score parameter.

For every image, stride-2 level-1 residuals are restored in the fixed order
`[origin=4, y=64, x=64, target=3]`. Exactly one model call creates this tensor;
all candidates reuse it. Let

\[
d_5(z)=3\left[\log(1+z^2/5)-\{\psi(3)-\psi(2.5)\}\right].
\]

The predeclared primary is `OW99`: clip `abs(z)` at
\(t_5^{-1}(0.995)\), evaluate \(d_5\), and negate its full equal-weight
mean. `PMED8` is the negative median of target-equal circular-forward 8x8
means of \(d_5\). `PCVAR8_10` is the negative mean of the lowest 10% of those
patch means. `PCC8_10` first forms
\(b=1[|z|\le t_5^{-1}(0.75)]\), averages targets and circular-forward 8x8
patches, takes the pointwise minimum over four origins, then averages the
highest 10%. The frozen `low_D1` score is reported as a baseline.

The third block contains 128 BigGAN-nature real images and 128 images from each
of VQDM, SD-v5, Wukong, ADM, GLIDE, and Midjourney. Selection excludes the
case-normalized path union of the first two 896-image blocks, filters only on
EXIF-transposed size at least 256, and orders candidates by the frozen salted
path hash. BigGAN fake, Chameleon, and DDA-COCO are forbidden.

The runner writes the full selection manifest and its SHA256 digest, raw and
one-sided standardized scores, per-generator/macro/minimum/pooled AUROC, and an
access audit. Existing completed outputs cannot be overwritten.
