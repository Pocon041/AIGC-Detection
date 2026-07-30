# Conditional Spectral Dispersion D0 v1

状态：**冻结**  
冻结日期：2026-07-29  
环境：`EIT`  
基础 Git commit：`428deda978d8f366713b06cfccf469e71fe68e52`

## 研究问题

在真实条件预测已经有效的前提下，给定固定小波低频条件后，高频残差的
协方差谱形状是否提供超越条件均值偏差、中心残差尺度和无条件小波统计的
检测信息？

该研究检验的是所选小波表示下的 **conditional second-order spectral
geometry**，不把二阶协方差代理表述为真实内在维数，也不声称奈奎斯特
定理必然保证真假可分。

## 数据权限和执行顺序

内部 real-only 数据严格拆分为：

1. `pred_train`：训练 conditional predictor 和估计 unconditional baseline；
2. `pred_validation`：早停与 predictor gate；
3. `white`：白化、收缩、median/MAD 和 shape regression；
4. `calibration`：只建立固定标量分数的 conformal reference；
5. `test_real`：内部真实测试。

同一 parent image 及其所有变换版本必须绑定。内部各集合在同一真实来源内
分层且互斥。完整未见来源只用于外部验证；内部 calibration 对外部来源
不提供 conformal 覆盖保证。

在 predictor gate 通过前，禁止读取任何真实生成器 test AUROC。允许使用
解析单元测试和人工合成数组检查代码正确性。

## 固定输入

- 解码为 gamma-coded sRGB，数值范围 `[0, 1]`；
- 亮度：

  \[
  Y=0.299R+0.587G+0.114B;
  \]

- 输入为不插值的 `256×256` 中心裁剪；
- 任一边不足 256 像素的图像不进入协议；
- 不使用随机裁剪、数据增强或按类别选择样本。

## 固定小波与局部向量

使用 PyWavelets 1.8.0 的二维 SWT：

- wavelet：`sym4`；
- level：3；
- `norm=true`；
- `trim_approx=false`；
- SWT 的周期边界；
- 从每侧排除 32 像素后再抽 patch。

对每个尺度 \(j\in\{1,2,3\}\) 和方向
\(o\in\{H,V,D\}\)，定义

\[
H_i=\operatorname{vec}(W_{j,o}[\mathcal P_i])\in\mathbb R^{16},
\qquad |\mathcal P_i|=4\times4.
\]

低频条件为同层近似系数的对齐上下文：

\[
L_i=A_j[\mathcal N(\mathcal P_i)],
\qquad |\mathcal N(\mathcal P_i)|=16\times16.
\]

上下文与高频 patch 具有相同几何中心。主 stride 为 4，每张图每个子带
确定性均匀抽取最多 64 个位置。预测器不能看到原图、任何高频子带、来源、
编码格式或真假标签。

## Predictor

一个共享的小型 CNN 接收 \(L_i\)，并使用固定的九子带 embedding，输出
16 维条件均值和尺度：

\[
\widehat\mu_i,\widehat s_i=f_\theta(L_i,j,o),
\qquad
\widehat s_i=\operatorname{softplus}(a_i)+10^{-4}.
\]

Gaussian NLL 使用 FP32：

\[
\mathcal L_{\mathrm{NLL}}
=
\frac12\left[
\frac{(H-\widehat\mu)^2}{\widehat s^2}
+2\log\widehat s
+\log(2\pi)
\right].
\]

模型主体也使用 FP32。优化器为 AdamW，学习率 \(10^{-3}\)，
weight decay \(10^{-4}\)，batch size 512，最多 12 epochs，
real validation NLL 早停 patience 3。所有随机种子为 `20260729`。

无条件基线在 `pred_train` 上按子带和 patch 坐标估计
\(\mu_{0,j,o}\) 与 \(s_{0,j,o}\)。

## Predictor gate

先在每张 validation 图内聚合所有位置、维度和子带的指标，再以图像为
推断单位做 5000 次配对 bootstrap：

\[
\Delta_{\mathrm{NLL},i}
=
\mathrm{NLL}_{\mathrm{cond}}(x_i)
-
\mathrm{NLL}_{\mathrm{uncond}}(x_i).
\]

必须满足：

\[
\operatorname{UpperCI}_{95\%}
\left[\operatorname{mean}(\Delta_{\mathrm{NLL}})\right]<0
\]

且

\[
\Delta_\mu
=
\operatorname{MSE}(\mu_0)
-
\operatorname{MSE}(\widehat\mu(L))
>0.
\]

同时报告整体及各子带的
\(\mathbb E[r]\)、\(\mathbb E[r^2]\)、
\(\Pr(|r|\le1)\)、\(\Pr(|r|\le2)\)。

若 gate 失败，结论固定为 `Conditional operator not established`，
而不是 `CSD hypothesis rejected`。

## 冻结的残差几何

\[
r_i=\frac{H_i-\widehat\mu_i}{\widehat s_i},
\qquad
z_i=(\Sigma_R+10^{-4}I)^{-1/2}r_i.
\]

单图中心化协方差：

\[
\bar z=\frac1N\sum_i z_i,\qquad
C_{\mathrm{sample}}
=
\frac1{N-1}\sum_i(z_i-\bar z)(z_i-\bar z)^\mathsf T.
\]

令

\[
m=\frac{\operatorname{tr}C_{\mathrm{sample}}}{d},
\]

采用固定 \(\rho=0.1\) 的保迹收缩：

\[
\widehat C_\rho
=(1-\rho)C_{\mathrm{sample}}+\rho mI.
\]

底层统计：

\[
S_{\mathrm{bias}}=\frac{\|\bar z\|_2^2}{d},
\quad
S_{\mathrm{scale}}=\log(m+10^{-8}),
\quad
S_{\mathrm{shape}}
=-\frac1d\log\det\left(\frac{\widehat C_\rho}{m}\right).
\]

若 \(m<10^{-8}\)，固定令该子带的标准化 shape 贡献为零，保持池化分母
不变，并只把 `invalid_shape_rate` 作为数值审计量。

在 `white + calibration real` 中：

- 任一子带无效率超过 5%，协议失败；
- 全部图像—子带总体无效率超过 1%，协议失败。

## Shape 控制与固定分数

在 `white` 上按子带拟合固定 Huber regression：

\[
S_{\mathrm{shape},k}
=
\beta_{0,k}
+\beta_{1,k}S_{\mathrm{bias},k}
+\beta_{2,k}S_{\mathrm{scale},k}
+\eta_k.
\]

Huber 参数固定为 `epsilon=1.35, alpha=0, max_iter=1000`。所有 bias、
scale 和 shape residual 均用 `white` median 与
\(1.4826\,\mathrm{MAD}\) 标准化，MAD floor 为 \(10^{-6}\)。

九个子带固定等权池化：

\[
B=\frac1K\sum_k u_{\mathrm{bias},k}^2,\quad
E=\frac1K\sum_k u_{\mathrm{scale},k}^2,\quad
Q=\frac1K\sum_k u_{\mathrm{shape},k}^2.
\]

唯一主分数：

\[
T_{BE}=B+E,\qquad T_{BEQ}=B+E+Q.
\]

Conformal 只校准预先固定的标量 \(T\)：

\[
p_T(x)
=
\frac{1+\sum_{x_i\in\mathcal D_{\mathrm{cal}}}
\mathbf1[T(x_i)\ge T(x)]}
{|\mathcal D_{\mathrm{cal}}|+1}.
\]

AUROC 直接使用 \(T\)，固定使用 `≥` 处理 conformal ties。

空间稳定性审计固定使用 `white` 中按 manifest 顺序排列的前 16 张图，
在严格的 \(8\times8\) patch-grid 上对
\(b\in\{2,4,8\}\) 各执行 200 次 moving-block bootstrap。该审计只报告
单图 shape 的区间宽度和不同 block 大小的敏感性，不把空间 block 当成
独立图像样本。

## Raw 对照与 Go/No-Go

Raw/unconditional 分支只把 conditional predictor 替换为
\((\mu_0,s_0)\)。两个分支使用相同 patch、维度、\(\rho\)、统计量、
池化与 calibration 规则，并分别在同一个 `white` 集上估计各自白化矩阵。

\[
\Delta_{\mathrm{cond}}
=
\operatorname{MacroAUC}(T_{BEQ}^{\mathrm{conditional}})
-
\operatorname{MacroAUC}(T_{BEQ}^{\mathrm{unconditional}}),
\]

\[
\Delta_{\mathrm{shape}}
=
\operatorname{MacroAUC}(T_{BEQ}^{\mathrm{conditional}})
-
\operatorname{MacroAUC}(T_{BE}^{\mathrm{conditional}}).
\]

进入 D1 必须同时满足两个差值的层级配对 bootstrap 95% CI 下界大于零，
至少两个预注册生成家族方向一致，且结果不由单一子带、编码历史或数值
正则主导。

GenImage-Tiny 保留为快速敏感性实验。由于真实 JPEG 历史与生成 PNG
历史不匹配，仅凭该数据不能授权 D1；核心 Go 结论还要求统一来源与编码
管线的数据。
