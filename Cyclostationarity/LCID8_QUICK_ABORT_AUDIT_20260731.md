# LCID8 quick-run performance abort audit

The first invocation of the quick runner used protocol SHA256
`90fa5c43907eda4999ba9fc54ad67ca77e4456b7e727bc1da3448955d127a419`.
It was manually terminated because the explicit overlapping-window LCID8
implementation was too slow for a quick pilot.

At termination, the output contained only `.run.lock` and
`selection_manifest.csv`.  There was no `scores.csv`, `metrics.json`,
`access_audit.json`, `report.md`, or AUROC output.  Third-block image pixels had
already been decoded and some scores had been computed in process memory, but no
score or label-dependent result was persisted or inspected.  Chameleon and
DDA-COCO were not accessed.

The replacement changes only the numerical evaluation of the same frozen
LCID8 statistic.  For each circular window it uses

\[
\sum_j p_j\log p_j
=
\frac{\sum_j a_j\log a_j}{\sum_j a_j}
-\log\sum_j a_j,
\qquad a_j=e_j^2,
\]

instead of materializing every overlapping `8x8` window.  Before restarting,
the optimized and explicit maps were compared on a deterministic random
`128x128` field: maximum absolute difference
`7.494005416219807e-16`, identical invalid-window masks, and exact tested
invariance under multiplication by `0.25`.  No score direction, residual,
window, cohort, or decision threshold changed.
