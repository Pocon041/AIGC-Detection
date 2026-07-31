# Nyquist-surrogate 深度研究结论与下一阶段算子

日期：2026-07-31  
约束：Strict Real-Only；GenImage 只在真实门槛冻结后读取一次；Chameleon 不参与训练、阈值、特征选择或方法选择。

## 1. 最终理论定位

原始强命题不能成立：

> 只要生成网络含上下采样，根据 Nyquist 定理，最终图像就一定存在固定频谱损失。

原因包括：临界抽取可由完美重建滤波器组无损实现；U-Net 的高分辨率 skip 可绕过 bottleneck；点非线性能重新产生高频；StyleGAN3 可显著消除内部 alias；DiT 不要求经典卷积 U-Net。另一方面，真实相机也含光学 MTF、传感器采样、CFA/ISP、resize 与 JPEG。

因此论文命题应冻结为：

> **某些神经生成管线的多尺度合成，使最终图像的局部、条件化 polyphase/null-space innovation 联合几何偏离真实采样链形成的自然图像分布。**

这不是 Nyquist 的确定性推论，而是受 multirate 理论约束、可由 Real-Only 数据学习、并可通过负对照证伪的统计假设。

## 2. 现有结果告诉我们的内容

- Nyquist surrogate v1 的 GenImage Macro-AUROC 为 `0.7527`，最低生成器 `0.5812`；历史 target-unadapted Chameleon 为 `0.6649`。
- v2 中 Gaussian blur 的 surrogate 区分度反而高于 down-up，sampling-specificity margin 为 `-0.0519`。所以当前信号主要是 generic low-pass/sharpness。
- factor-2/factor-4 二维非负锥的缓存复算为 `0.7512`，未超过 v1；继续增加尺度或调锥权重不会产生新机制。
- 全局相位/多相统计约 `0.54`，test-time 再采样响应在 GenImage/Chameleon 约 `0.52/0.50`；全局周期和主动响应已被否定。
- 条件依赖在真实配对上可学（pair-AUC `0.9221`），却在 GenImage 上反向（`0.4544`）。因此不能再把“依赖强度”直接当检测分数，必须评价**实际观测 innovation 的条件典型性**。

## 3. 必要的新负对照：解析地分离 low-pass 与 alias

对二维 factor-\(s\) 的线性 analysis–decimation–synthesis 算子 \(R_{s,h,g}\)，频域输出可写成一个直接项与若干 alias-fold 项之和：

\[
Y(\omega)
=
T_0(\omega)X(\omega)
+
\sum_{k\neq 0}T_k(\omega)
X\!\left(\omega+\frac{2\pi k}{s}\right).
\]

定义一个不含抽取格点、只保留直接传递函数的 LTI 对照：

\[
B_{s,h,g}x
=
\mathcal F^{-1}\!\left[T_0(\omega)X(\omega)\right].
\]

则

\[
a_{s,h,g}(x)
=
R_{s,h,g}x-B_{s,h,g}x
\]

在线性模型中只含 alias-fold 项。它比“随便找一个 Gaussian blur”更严格：两条路径共享相同的 baseband/MTF，差异才接近采样格点效应。真实图只用于构造 paired surrogate；fake 不参与方向、坐标或阈值学习。

## 4. TOP 1：LPICS

全名：**Local Polyphase Innovation Covariance Spectrum**。

### 4.1 全相位 lifting

对每个 \(2\times2\) cell，收集四相位：

\[
p_u=
\begin{bmatrix}
x_{2u} &
x_{2u+e_x} &
x_{2u+e_y} &
x_{2u+e_x+e_y}
\end{bmatrix}^{\!\top}.
\]

用正交 Haar/polyphase 基把它分成一个 range 分量和三个 null/contrast 分量：

\[
\begin{bmatrix}l_u\\ n_u\end{bmatrix}
=
H_4p_u,
\qquad
n_u\in\mathbb R^3.
\]

其中 \(l_u\) 表示 cell 平均，\(n_u\) 表示水平、垂直和对角 innovation。

### 4.2 条件白化

只在真实图上，由低频邻域、局部边缘方向、纹理能量、估计 JPEG/MTF nuisance 构造上下文 \(c_u\)，预测 null innovation 的条件中心与共享局部尺度：

\[
\widehat\mu_u=g_\theta(c_u),
\qquad
z_u=
\frac{n_u-\widehat\mu_u}{\widehat\tau_u+\epsilon}.
\]

这里优先采用 GSM/Student-t 的共享尺度，而不是三个彼此独立的 Gaussian \(\mu,\sigma\)。

### 4.3 局部联合几何

在窗口 \(W(u)\) 内估计保迹正则化 covariance：

\[
C_u
=
(1-\rho)\widehat C_u
+
\rho\frac{\operatorname{tr}(\widehat C_u)}{3}I,
\qquad
\widetilde C_u=\frac{C_u}{\operatorname{tr}(C_u)}.
\]

以 \(\widetilde C_u\) 的有序特征值作为主表征：

\[
\lambda_u=(\lambda_1,\lambda_2,\lambda_3),
\qquad
\sum_i\lambda_i=1.
\]

可派生：

\[
H_{\mathrm{rank}}(u)
=
-\sum_i\lambda_i\log\lambda_i,
\qquad
L_{\det}(u)
=
-\log\det(\widetilde C_u+\epsilon I).
\]

输入平移只会置换四个 polyphase 分量；该置换在 null 子空间中对应正交相似变换，因此 covariance 的特征值不变。这解决了旧 CITS 固定 patch offset 不稳定和旧 global phase origin 的问题。

### 4.4 Nyquist-surrogate 定向

在真实图上构造 MTF 匹配的 paired effect：

\[
d_{s,h}
=
\mathbb E_{x\sim\mathcal D_{real}}
\left[
\phi(R_{s,h}x)-\phi(B_{s,h}x)
\right],
\]

其中 \(\phi\) 是上述局部 covariance-spectrum 特征。仅保留跨来源、跨 kernel、跨 scale 符号和方向稳定的低维子空间 \(U_{alias}\)。

对测试 patch 的被动分数为：

\[
s_u(x)
=
\left\|
\left[
U_{alias}^{\top}
\Sigma_{real}(c_u)^{-1/2}
\bigl(\phi_u(x)-m_{real}(c_u)\bigr)
\right]_+
\right\|_2.
\]

图像级分数不用全局平均，而固定为局部上尾：

\[
S_{\mathrm{LPICS}}(x)
=
\operatorname{CVaR}_{\alpha}
\{s_u(x)\}_{u},
\qquad \alpha=0.9\;\text{（预注册）}.
\]

### 4.5 为什么它不是旧实验的换名

- 不是 radial PSD/高频能量：covariance 先 trace-normalize，只研究 joint shape。
- 不是固定 checkerboard：不扫描周期峰，且 phase origin 置换不改变特征值。
- 不是 test-time response：测试图只计算被动局部表征；主动 down-up 只用于 real surrogate 定向。
- 不是旧 CMI：评价观测 innovation 在 real 条件分布中的位置，不评价一个总体依赖强弱。
- 不是 NPR 的复刻：NPR 固定选择一个 2x2 reference pixel 后用真假监督 CNN；LPICS 使用全相位联合谱、Real-Only 条件白化和冻结阈值。

## 5. 其余四个高价值候选

### TOP 2：SRN-CPL

**Sampling Range/Null Conditional Pseudolikelihood**。固定一个正交或 tight filter bank：

\[
r=P_Ax=A^\dagger Ax,
\qquad
n=(I-P_A)x.
\]

用 conditional GSM/Student-t mixture 拟合 \(p(n\mid r,c)\)，再逐个 mask null 分量：

\[
S_{\mathrm{CPL}}(x)
=
\sum_j-log p_\theta(n_j\mid r,n_{-j},c).
\]

最终使用 PIT/coverage/typicality rank，而非原始高维 NLL。它比 Freq_MAE 的单一 \(\mu,\sigma\) 更能表达重尾、共享尺度和子带互条件。

### TOP 3：MTF-Contrastive Polyphase Encoder

只用真实图训练局部 encoder，使原图与 MTF-matched blur 表征接近，而与含抽取格点的 down-up 表征分离：

\[
\mathcal L
=
\|f(x)-f(Bx)\|_2^2
+
\left[m-\|f(Rx)-f(Bx)\|_2\right]_+^2.
\]

测试时只对 \(f(x)\) 做 real-only conditional density/one-class scoring。优点是可学习非线性 alias 线索；风险是过拟合 surrogate kernel，因此排在解析 LPICS 之后。

### TOP 4：HIRP

**Hierarchical Innovation Rank Profile**。将相邻尺度的标准化 null innovations 按父子位置堆叠，计算局部 block covariance/Hankel 的 trace-normalized singular spectrum、parent–child canonical correlation 与有效秩比。它利用自然图像跨尺度 GSM persistence，而不是固定频率能量。

### TOP 5：AAFPC

**Alias-Fold Phase Coherence**。在条件白化后，计算 alias-equivalent 频率对 \(\omega\) 与 \(\omega+\pi e_x,\omega+\pi e_y\) 的归一化 cross-coherence，并用 coherence matrix 的特征值做相位原点不变聚合。它直接测试 folded replica 的相位耦合；但 JPEG、CFA 和 resize 也可能产生耦合，因此只能作为一次性探索支线。

## 6. 所有候选共同的机制门槛

MTF-matched control 不应成为一个用于提分的融合分支，而应是失败判据：

1. surrogate 中 down-up 与 matched blur 的 baseband attenuation 必须匹配；
2. 新特征必须显著区分二者，而普通 energy/PSD baseline 不应做到同等程度；
3. phase-origin shift 后分数秩相关需预注册为 \(\rho_s\ge0.95\)；
4. real held-out 的各来源 FPR 上限要同时满足，不能只看 pooled FPR；
5. JPEG/resize nuisance 分层后方向必须稳定；
6. 未通过这些 real/surrogate gate，不得读取 GenImage fake；
7. GenImage 只允许一次冻结评价；Chameleon 保持最终 target-unadapted 测试，且不作阈值重校准。

## 7. 最小实验顺序

### P0：LPICS 解析门槛

- 先复用 CIMC/CITS 的 real 局部缓存，验证全相位 covariance spectrum、shift invariance 和局部 CVaR；不读 fake。
- 仅补充小规模 input-domain paired surrogate：3 个 real 来源 × 32 图 × factor 2/3 × 2 个 kernel，并各自构造解析 MTF-matched control。
- 固定 Haar、一个窗口尺寸、一个 shrinkage、一个 CVaR；不做网格搜索。
- 与同维度 energy、radial PSD、固定 NPR 差分做公平 baseline。

### P1：冻结后一次 GenImage

- 采用固定 128 real + 6×128 fake 的现有同图 cohort。
- 报告 Macro-AUROC、min-generator AUROC、内部阈值下 GenImage real FPR/fake TPR、按 JPEG/分辨率分层结果。
- 若不超过 v1，或 min-generator 继续低于 0.60，则停止 LPICS，不再调 fake-directed 权重。

### P2：只有 P0/P1 成功才训练 SRN-CPL

- 先过 conditional-vs-unconditional held-out real NLL gate；
- 再检查 PIT coverage、数值无效率、跨来源 FPR；
- 最后才做一次 GenImage 和一次 Chameleon。

## 8. 一句话论文主线

> **Real-only modeling of local conditional polyphase innovation geometry under nuisance-matched sampling lineages.**

中文：

> **在采样链 nuisance 匹配条件下，对真实图像的局部条件多相创新几何进行 Real-Only 建模。**

这保留了 Nyquist/multirate 的理论核心，同时避开“U-Net 必然丢失固定高频、因此所有生成图都可分”这一不可成立的绝对化结论。

详细一手文献与证据边界见 [sources/nyquist_surrogate_literature_20260731.md](sources/nyquist_surrogate_literature_20260731.md)。

