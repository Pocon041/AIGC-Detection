# LPICS P0b 冻结协议

_90 维 nuisance-null descriptor contrast 的 real-only 机制协议，冻结于 2026-07-31_

---

## 🎯 研究问题与边界

P0 已表明，90 维 LPICS shape descriptor 能显著区分 \(B\) 与 \(R_p\)，但该可分性没有超过 \(x\rightarrow B\) 的 generic low-pass 效应。P0b 因而只检验一个更窄也更有价值的问题：从真实图解析干预得到的 direct low-pass nuisance span 中，是否还存在跨来源、跨 phase 同向且可独立检测的 alias 分量。

本协议只允许使用 P0 已登记的真实图及其解析构造的 \(x,B,R_p\)。fake、GenImage fake、Chameleon 与 DDA-COCO 均不得参与拟合、选择、校准、阈值、失败修补或协议修改。任何门槛失败都停止 P0b，并转向 SRN-CPL；不得降低门槛后重跑。

父协议固定为 `lpics_p0_protocol_v1.json`，SHA-256 为：

```text
a8030b1d37a46240951dec27ee581af1b05650e4a7f6d3db3efadb50a8d92425
```

P0b 原样继承父协议的 CITS predictor、真实 manifest、crosswalk、九子带 residual 标准化、中心裁剪、四个 partition origin、Haar range/null、局部 covariance、匹配多速率 \(x/B/R_p\) 定义、解析恒等式及无效 patch 规则。

## 📋 数据角色

五个真实来源及每来源的固定拆分均不改变：

| 角色 | 每来源图数 | P0b 中的唯一用途 |
| --- | ---: | --- |
| `scale_fit` | 64 | 用 original view 拟合 90 维中心与 covariance whitener |
| `direction_fit` | 16 | 用 \(x,B,R_p\) 拟合 nuisance span 与 alias direction |
| `intervention_gate` | 16 | 独立机制门槛与 LOSO paired-win |
| `reference_fit` | 16 | original view 的固定真实阈值 |
| `predictor_gate` | 32 | held-out real FPR 与实际一像素平移审计 |

来源固定为 `imagenet`、`coco_train`、`lsun`、`flickr2k_hr` 与 `div2k_train_hr`。不同角色之间不允许路径或内容重叠。

## 📚 90 维 shape-only descriptor

对每张 residual map stack，沿用 P0 的九个子带、两个 ALR shape 坐标以及全部四个真实 partition origin。每个子带、每个 shape 坐标分别在所有有效 origin-spatial cells 上计算五个固定分位数：

\[
\mathcal Q=\{0.10,0.25,0.50,0.75,0.90\}.
\]

因此 descriptor 为

\[
f(x)\in\mathbb R^{9\times2\times5}=\mathbb R^{90}.
\]

布局固定为 `subband-major -> coordinate-major -> quantile-major`，分位数采用 NumPy `linear` 方法。无效 patch 不进入分位数，但仍进入父协议的独立无效率审计。primary descriptor 不包含 log-trace、energy 或其他后加特征。

空间 stride 固定如下：`scale_fit` original 与 `direction_fit` 的 \(x,B,R_p\) 使用 4；`intervention_gate`、`reference_fit`、`predictor_gate` 及 translation audit 使用 dense stride 1。全部 descriptor 与线性代数使用 FP64。

descriptor cache 固定为 `lpics-p0b-descriptor-v1`，根目录为 `outputs/realonly_lpics_p0b/cache_descriptors`。fingerprint 必须同时绑定输入内容 SHA-256、view kind、stride、representation 子集、P0 protocol SHA-256 以及全部相关实现哈希；NPZ 采用原子替换写入，读取时任何 identity 字段缺失或不等均视为 cache miss。

## ⚙️ Real covariance whitening

只用 `scale_fit` original descriptor 拟合

\[
\mu=\frac1N\sum_{i=1}^{N}f(x_i),
\qquad
S=\frac1{N-1}\sum_{i=1}^{N}
(f(x_i)-\mu)(f(x_i)-\mu)^\top.
\]

每来源图数相同，因此 pooled fit 对五来源等权。禁止逐坐标标准化。covariance 只采用保迹收缩：

\[
\Sigma_{0.2}
=0.8S+0.2\frac{\operatorname{tr}(S)}{90}I.
\]

不加 ridge。若 \(\operatorname{tr}(S)\) 非有限或不大于 \(10^{-12}\)，协议失败。白化矩阵固定为对称 FP64 逆平方根

\[
W=\Sigma_{0.2}^{-1/2}.
\]

## 🔍 Matched-direct nuisance span

在 `direction_fit` 中，对每个来源 \(s\) 先计算 whitened direct effect：

\[
n_s=\mathbb E_{i\mid s}
\left[W\bigl(f(B_i)-f(x_i)\bigr)\right].
\]

五个 \(n_s\) 必须先分别单位化，再作为行组成 \(N\in\mathbb R^{5\times90}\)。禁止按效应大小调 rank。对

\[
N=U\operatorname{diag}(\sigma)V^\top
\]

做 SVD，rank 完全采用标准机器精度规则：

\[
\tau=\max(5,90)\,\epsilon_{64}\,\sigma_{\max}(N),
\qquad
r=\#\{\sigma_j>\tau\}.
\]

令 \(V_r^\top\) 为通过该规则保留的 right-singular row basis，则 nuisance-orthogonal projector 为

\[
P_\perp=I-V_rV_r^\top.
\]

这与对 \(N^\top\) 使用 left-singular basis 数学等价，但实现布局固定为 source rows。对每个投影后的 alias effect，正交误差固定定义为

\[
\epsilon_{sp}
=
\frac{\max_k\left|\langle \widetilde a_{sp},V_{h,r,k}\rangle\right|}
{\max(\lVert\widetilde a_{sp}\rVert_2,10^{-12})}.
\]

全部 cell 的最大归一化正交误差不得超过 \(10^{-10}\)。任一 effect norm 非有限或不大于 \(10^{-12}\) 时协议直接失败。

## 🎯 Alias direction 与单格留一门槛

对每个来源 \(s\) 与 phase \(p\)，计算

\[
a_{sp}=\mathbb E_{i\mid s}
\left[W\bigl(f(R_{p,i})-f(B_i)\bigr)\right],
\qquad
\widetilde a_{sp}=P_\perp a_{sp}.
\]

20 个 source-phase cell 必须分别满足

\[
\eta_{sp}
=\frac{\lVert\widetilde a_{sp}\rVert_2}
{\lVert a_{sp}\rVert_2}
\ge0.25.
\]

随后先逐格单位化

\[
u_{sp}=\frac{\widetilde a_{sp}}
{\lVert\widetilde a_{sp}\rVert_2},
\]

再对 20 格严格等权平均并单位化：

\[
v=\frac{\frac1{20}\sum_{s,p}u_{sp}}
{\left\lVert\frac1{20}\sum_{s,p}u_{sp}\right\rVert_2}.
\]

不允许逐格翻号。为避免某格通过自身参与均值而产生虚假一致性，对每个 cell \(c\) 另建

\[
v_{-c}=\operatorname{normalize}
\left(\frac1{19}\sum_{j\ne c}u_j\right),
\]

并要求全部 20 格满足

\[
u_c^\top v_{-c}\ge0.20.
\]

最终被动图像分数固定为

\[
T(x)=v^\top P_\perp W\bigl(f(x)-\mu\bigr).
\]

不加截断、不取绝对值，也不根据 gate 结果重新定向。

## 🔄 五折 LOSO 来源泛化门槛

每次完整留出一个来源 \(h\)。该来源的全部 `scale_fit` 与 `direction_fit` 行均不得参与 fold 的中心、covariance、whitener、nuisance span 或 common direction 拟合。训练 fold 只包含其余四来源与 16 个 source-phase alias cells。

模型冻结后，held-source `direction_fit` 只用于计算四个未见 phase effect：使用训练 fold 的 \(W\) 与 \(P_\perp\) 投影，保持原始符号，并要求每个 phase 与训练 common direction 的 cosine 均不低于 0.20。held-source `intervention_gate` 只用于 paired test，并要求每个 phase 的

\[
\Pr[T(R_p)>T(B)]+
\frac12\Pr[T(R_p)=T(B)]\ge0.70.
\]

五个 held source、四个 phase 必须全部通过；held source 不允许任何形式的 adaptation。

## 📊 独立机制与数值门槛

完整五来源模型只在独立 `intervention_gate` 上接受检验。沿用 P0 的四项机制门槛：

\[
\min_p\operatorname{AUROC}(T(B),T(R_p))\ge0.80,
\]

\[
\min_p\operatorname{AUROC}(T(B),T(R_p))-D_{\mathrm{LP}}\ge0.20,
\]

其中

\[
D_{\mathrm{LP}}
=\max\{\operatorname{AUROC}(T(x),T(B)),
1-\operatorname{AUROC}(T(x),T(B))\}.
\]

同时要求

\[
\frac{\operatorname{median}|T(B)-T(x)|}
{\operatorname{median}_{i,p}|T(R_p)-T(B)|}
\le0.5,
\]

并且每个 source-phase 的 paired win rate 不低于 0.70。AUC 与 paired win 中的并列值权重均固定为 0.5。

数值门槛亦沿用 P0：任一 fit/gate 子带的无效率不超过 5%，所有 image-subband-patch 组合的总体无效率不超过 1%。在 `predictor_gate` 每来源固定前两张图上实施 \((1,0),(0,1),(1,1)\) 三个实际循环平移，最大被动分数差不得超过 \(10^{-8}\)。

## 🔐 阈值、FPR 与执行顺序

只有解析恒等式、whitener、nuisance projector、20 格 retention、20 格 leave-one-cell-out cosine、五折 LOSO、独立机制、数值与 translation 门槛全部通过，才允许读取 `reference_fit` original score。

每个真实来源分别取经验 95% `higher` quantile，再取五者最大值作为唯一阈值。以严格的 \(T(x)>\tau\) 判为异常。随后只在 `predictor_gate` originals 上验证 source-macro FPR 不超过 5%，且每来源 FPR 不超过 10%。阈值冻结后不得因任何外部结果重校准。

## ⚠️ 失败语义

任一门槛失败时，唯一允许的结论是：

\[
\boxed{\text{LPICS P0b nuisance-orthogonal descriptor direction not established}.}
\]

这只否定当前线性 nuisance-null descriptor 路线，不等于否定全部 Nyquist-surrogate 假设。失败后停止 P0b，在不访问 fake、GenImage fake 或 Chameleon 的前提下转向预注册的 SRN-CPL 路线。
