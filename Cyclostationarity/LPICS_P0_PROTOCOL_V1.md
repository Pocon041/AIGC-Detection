# LPICS P0 冻结协议

## 研究问题

本阶段不再检验“某个固定棋盘格峰是否存在”，而检验一个更严格的问题：在 direct transfer 完全匹配时，局部 polyphase innovation covariance 的谱形状能否识别 phase-dependent alias，并且这种分数在未参与拟合的真实来源上保持稳定。

P0 只允许使用已登记真实图及其解析构造的 surrogate。fake、GenImage fake、Chameleon 与 DDA-COCO 都不能参与拟合、选择、校准、阈值或失败后的修补。

## 解析对照

固定 factor 2 与一维分析、合成核

\[
h=g=\frac1{16}[1,4,6,4,1].
\]

二维核为外积。对 residual map \(x\)，定义

\[
z=H*x,
\qquad
R_p=G*(4M_pz),
\]

\[
B=G*z=\frac14\sum_{p\in\{0,1\}^2}R_p,
\qquad
A_p=R_p-B.
\]

因此 \(B\) 与每个 \(R_p\) 共享完全相同的 direct transfer，

\[
D(\omega_x,\omega_y)
=
\cos^8\frac{\omega_x}{2}
\cos^8\frac{\omega_y}{2},
\]

而 \(A_p\) 只保留该线性模型中的 phase-dependent alias-fold 项。实现固定使用 FP64、`reflect` 边界、无 clip、无量化、无算子内 JPEG，并在最终输出统一裁掉 32 像素边缘。

## 被动 LPICS 表征

九个条件 SWT residual 首先使用 CITS 已冻结、仅由真实图拟合的逐子带全局 median/MAD 做标准化。该逐子带仿射变换不改变有效 patch 的 trace-normalized eigen-shape，只把 trace 数值门槛统一成无量纲定义；参数不在 P0 重估。随后对每个子带枚举四个真实的 \(2\times2\) partition origin。每个 cell 的四相位用正交 Haar 分成一个 range 与三个 null innovation，并在 null 三维向量的局部 \(3\times3\) 邻域估计

\[
C_u=(1-\rho)\widehat C_u+ho\frac{\operatorname{tr}(\widehat C_u)}3I,
\qquad \rho=0.1,
\]

并做 trace normalization。主坐标是升序特征值的两个 ALR：

\[
\phi_u=
\begin{bmatrix}
\log(\lambda_{\max}/\lambda_{\min})\\
\log(\lambda_{\mathrm{mid}}/\lambda_{\min})
\end{bmatrix}.
\]

四个 partition origin 与全部空间位置在测试时 dense pooling，不选固定 patch offset。这样一像素循环平移只置换被汇总的局部集合，而不会改变被动图像分数。

## Real reference 与 alias direction

`scale_fit` 的每来源 64 张真实图只用于拟合四个 log-trace context bin 中的 real 均值 \(m_{jk}\) 与 covariance \(\Sigma_{jk}\)。`direction_fit` 的另 16 张/来源只用于估计

\[
d_{jk}
=
\mathbb E[\phi(R_p)-\phi(B)].
\]

这里的 context cell 固定由未干预 parent-real patch 的 log-trace 指定，并由其 paired \(B,R_p\) 共同使用；不能用已经被低通改变的 \(B\) trace 重新分箱。正式运行前的 real-only smoke 已证明后一做法会把高能 cell 人为空置，因此本项作为 preflight 纠错显式记录，发生在任何 fake 访问之前。

为防止 alias 方向重新退化成 generic low-pass，使用完全相同的 \(x,B,R_p\) 有效 patch 三元组同时估计

\[
d_A=\mathbb E[\phi(R_p)-\phi(B)],
\qquad
d_L=\mathbb E[\phi(B)-\phi(x)],
\]

并在 real reference precision 内做固定 Gram-Schmidt：

\[
d_\perp
=
d_A-d_L\frac{d_L^\top\Sigma^{-1}d_A}
{d_L^\top\Sigma^{-1}d_L}.
\]

投影后 precision norm 至少保留原 alias norm 的 25%，归一化正交误差不超过 \(10^{-10}\)；否则说明二维谱形状没有独立于低通方向的可靠 alias 自由度，P0 直接失败，而不是调低门槛。

测试 patch 的有向分数固定为

\[
s_u=
\left[
\frac{
d_{jk}^{\top}\Sigma_{jk}^{-1}(\phi_u-m_{jk})
}{
\sqrt{d_{jk}^{\top}\Sigma_{jk}^{-1}d_{jk}}
}
\right]_+,
\]

图像分数为所有子带、所有 partition origin、所有位置的上尾

\[
S_{\mathrm{LPICS}}=\operatorname{CVaR}_{0.9}\{s_u\}.
\]

若局部 covariance trace 不超过 \(10^{-8}\)，该 patch 分数固定为零并保留在固定分母中；无效率另行审计。

## 必须先通过的机制门槛

在完全独立的 `intervention_gate` 真实图上，固定要求

\[
\min_p\operatorname{AUROC}(S(B),S(R_p))\ge0.80,
\]

\[
\min_p\operatorname{AUROC}(S(B),S(R_p))-D_{\mathrm{LP}}\ge0.20,
\]

其中

\[
D_{\mathrm{LP}}
=
\max\{\operatorname{AUROC}(S(x),S(B)),
1-\operatorname{AUROC}(S(x),S(B))\}.
\]

还要求

\[
\frac{\operatorname{median}|S(B)-S(x)|}
{\operatorname{median}_{i,p}|S(R_p)-S(B)|}
\le0.5,
\]

且每个 source-phase 的 paired win rate 至少为 0.70。它们共同防止 LPICS 再次退化成普通低通检测器。

## 阈值与开放世界边界

阈值只在 `reference_fit` 的真实 original view 上确定：分别取五个来源的经验 95% `higher` quantile，再取五者最大值。`predictor_gate` 的另 32 张/来源用于最终 real-only FPR：source-macro FPR 不超过 5%，每来源不超过 10%。

该阈值一旦冻结，在 GenImage 或 Chameleon 上都不重校准。Chameleon 只能在候选完全冻结后作为 target-unadapted zero-shot 终测，不能提供真实图阈值样本。

## 结论边界

本 P0 在条件 residual 域实施解析 intervention。因此即使通过，它证明的也是“LPICS 对 matched phase-dependent alias 具有特异响应且真实来源 FPR 可控”，还不是“生成网络内部上下采样必然在最终像素域留下同一个伪影”的因果定理。只有 P0 全部门槛通过，才允许建立独立冻结的 GenImage 一次性评价程序。
