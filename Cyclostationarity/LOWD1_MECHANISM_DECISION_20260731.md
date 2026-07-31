# low_D1 mechanism decomposition decision

## Decision

The third path-disjoint GenImage development block does **not** support
promoting a conditional-gain replacement for `low_D1`.

\[
\boxed{\text{Stop low-D1 component refinement; do not consume block 4.}}
\]

The next branch is a minimal hierarchical innovation-rank operator (HIRP),
which must test cross-scale parent-child structure rather than another
fine-scale amplitude, predicted-scale, or local-concentration statistic.

## Evidence

All quantities used the same frozen N1 checkpoint, the same standardized
level-1 tokens, and one matched F/N forward pair per image. Directions were
fixed before this run.

| Quantity | Meaning | Macro AUROC | Minimum generator AUROC |
|---|---|---:|---:|
| `low_D1` | replicated standardized-residual baseline | **0.773610** | **0.672302** |
| `A_F` | raw F mean-residual amplitude | 0.716258 | 0.601318 |
| `S_F` | predicted F log-scale, high direction | 0.284983 | 0.063477 |
| `-S_F` | opposite-sign scale audit | 0.715017 | 0.568604 |
| `R_FN` | mean-only conditional gain | 0.681346 | 0.436646 |
| `C_FN` | standardized coding-gap conditional gain | 0.596924 | 0.424927 |
| `G_NLL` | full Student-t conditional NLL gain | 0.740855 | 0.568726 |
| `low_D1_N` | null-only identity control | 0.688934 | 0.560303 |

The implementation identities held to at most (1.45\times10^{-15}):

\[
\begin{aligned}
\operatorname{lowD1}_F &= \operatorname{lowD1}_N+C_{FN},\\
R_{FN} &= 2(A_F-A_N),\\
G_{\mathrm{NLL}} &= (S_N-S_F)+C_{FN}.
\end{aligned}
\]

## What the result rules out

1. **The score is not succeeding through scale inflation.** Fake images tend
   to receive *smaller* F scales: `S_F` has Macro AUROC 0.285 in the proposed
   high-scale direction, whereas `-S_F` reaches 0.715. Thus the model is not
   making fake standardized residuals small by increasing \(s_F\).

2. **A universal excess low-to-high conditional dependence is not
   established.** `R_FN` falls below chance for ADM, and `C_FN` falls below
   chance for VQDM and Midjourney. Neither is competitive with `low_D1`.

3. **The complete conditional coding gain is not the missing detector.**
   `G_NLL` reaches 0.741 but remains below `low_D1`, and its minimum-generator
   AUROC is only 0.569. It is also scale-sensitive while N1 failed its
   upper-scale audit.

4. **The useful signal is closer to a standardized fine-scale innovation
   contraction than to one isolated component.** The pooled Spearman
   correlation between `low_D1` and standardized residual RMS amplitude
   (`ZAMP_F`) is 0.981, while raw amplitude and negative log-scale individually
   reach only about 0.716 Macro AUROC. Their heteroscedastic interaction and
   nonlinear Student-t aggregation matter, but local scale-free concentration
   was already rejected by LCID8.

These statements are mechanism diagnostics, not causal proof of a U-Net
sampling lineage. The model is trained only on real images, but the `low_D1`
direction and this decomposition are fake-informed development evidence.

## Consequence for the next experiment

The fourth SRN-lineage block remains unused by this score-development branch.
HIRP may use the already-developed third block for a quick screen, with no more
than three fixed cross-scale statistics. It may advance only if one statistic
improves materially over `low_D1` across all six generators; otherwise the
cross-scale branch stops as well. Chameleon remains sealed until an independent
GenImage confirmation succeeds.

Authoritative outputs:

- `outputs/exploratory_lowd1_mechanism_decomposition/report.md`
- `outputs/exploratory_lowd1_mechanism_decomposition/metrics.json`
- `outputs/exploratory_lowd1_mechanism_decomposition/scores.csv`
