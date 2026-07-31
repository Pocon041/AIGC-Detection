# SRN-CPL N0 v1（冻结开发审计）

N0 只验证一条最小命题：在原生亮度的多尺度、全 phase-path 正交 Haar 表示中，真实图的 range 在另外两个 null 分量之外，是否仍能改善目标 null 的条件预测。

对每个尺度分别拟合固定自由度 \(\nu=5\) 的 4 维 Student-\(t\)：

\[
z=(r,n_h,n_v,n_d).
\]

对每个目标 \(n_j\) 严格区分：

\[
M:p(n_j),\qquad
N:p(n_j\mid n_{-j}),\qquad
F:p(n_j\mid r,n_{-j}).
\]

逐图定义：

\[
\Delta_{\mathrm{joint}}=\overline\ell_M-\overline\ell_F,
\qquad
\Delta_{\mathrm{range}}=\overline\ell_N-\overline\ell_F.
\]

只有 \(\Delta_{\mathrm{range}}\) 隔离了 range 的额外信息。bootstrap 单位固定为图像并按五个真实来源分层，禁止把相关局部系数当作独立样本。

三种解析因子来自同一个 4 维 joint fit。`null-only` 在评分时不读取当前 range 观测，但 joint EM 的训练权重曾使用 range；因此它是相干的解析条件信息审计，不是独立训练、同容量的 range ablation。后者必须由 N1 的两个独立同构网络完成。

N0 同时检查 MSE 增益、PIT coverage、将 range 在图内打乱的负控制、EM/尺度数值和全 phase-path 汇聚的一像素平移误差。它不构造检测分数，也不读取任何 fake、GenImage evaluation、Chameleon 或 DDA-COCO 数据。

本审计复用了历史 720-real crosswalk，因此无论结果多好都只能叫开发证据，不能解锁外部测试。若解析 Student-\(t\) 失败，正确结论是：

\[
\boxed{\text{Analytic conditional lower bound not established}}
\]

而不是否定 Nyquist 约束的统计假设。N1 masked neural Student-\(t\) 必须另行冻结；正式 D0 还必须建立新的、内容不重叠的 real gate/calibration/reference/heldout split。
