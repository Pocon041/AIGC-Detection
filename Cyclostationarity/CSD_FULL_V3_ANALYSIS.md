# CSD full-map V3：伪影修正与高频均值增强

## 问题

V2 的条件尺度图出现明显的四像素周期条纹。审计发现：

- 基础尺度是每子带 \(4\times4\) 的 16 维向量，`j2_V` 四列基础尺度
  均值相差约 9%；
- 网络感受野半径约 14，但 \(16\times16\) context 到中心
  \(4\times4\) target 的安全边界只有 6，中心输出会读取 patch padding；
- 推理使用 stride 4 的无重叠回填，固定坐标偏差每四像素重复。

因此，该现象是 patch-coordinate/polyphase artifact，不是模型发现的
真实周期纹理。

## V3 设计

V3 同时满足以下约束：

1. 每个子带只有一个无条件均值和尺度标量，不存在 \(4\times4\) 坐标
   模板；
2. 模型是无坐标通道、无全局池化、无转置卷积的全卷积网络；
3. 训练输入为随机 \(64\times64\) crop，所有模 4 原点相位均可出现；
4. 理论感受野半径严格为 14，只在距离 crop 边界至少 14 像素的区域
   计算损失；
5. 推理一次输入完整 approximation map，不进行 patch 拼接；
6. 先用标准化 MSE 学习条件均值，再冻结均值与 backbone，用 Gaussian
   NLL 学习条件尺度。

训练使用 D0 原拆分中的前 128 张 predictor-train real 图像，验证使用
64 张 predictor-validation real 图像。均值和尺度 gate 通过前没有读取
fake。

## 条件均值结果

V3 在 64 张完整 real validation 图上的结果为：

\[
R^2_\mu
=
1-\frac{\operatorname{MSE}(H,\widehat\mu)}
{\operatorname{MSE}(H,\mu_0)}
=51.92\%.
\]

同时：

\[
\operatorname{Corr}(H-\mu_0,\widehat\mu-\mu_0)=0.723,
\]

\[
\frac{\operatorname{RMS}(\widehat\mu-\mu_0)}
{\operatorname{RMS}(H-\mu_0)}
=72.20\%.
\]

paired image-bootstrap MSE gain 95% CI 为：

\[
[3.50\times10^{-4},\,5.95\times10^{-4}],
\]

显著高于零。

相对 MSE gain 的主要子带结果为：

| 子带 | Relative MSE gain | Correlation |
|---|---:|---:|
| `j1_H` | 33.58% | 0.585 |
| `j1_V` | 33.55% | 0.593 |
| `j2_H` | 62.63% | 0.797 |
| `j2_V` | 63.10% | 0.800 |
| `j3_H` | 74.14% | 0.861 |
| `j3_V` | 69.80% | 0.843 |

三个 diagonal 子带仍明显较弱，说明当前低频上下文主要能够确定水平和
垂直方向性边缘；不应为提高视觉锐度而强迫对角条件均值偏离 MSE 最优解。

## 条件尺度与相位审计

冻结均值后的尺度结果为：

\[
\Delta\mathrm{NLL}_{\mathrm{cond-uncond}}
=-0.2907,
\]

95% CI 为：

\[
[-0.3106,\,-0.2716].
\]

标准化残差满足：

\[
\mathbb E[r]=0.0770,\qquad
\mathbb E[r^2]=0.8626.
\]

尺度仍略偏保守，但 NLL 改善稳定成立。

16 个 \((y\bmod4,x\bmod4)\) 相位的尺度均值相对范围仅为：

\[
0.0057\%,
\]

远低于预注册的 2% artifact gate。16 相位间的 conditional-mean
\(R^2\) 范围为 0.352%，也没有相位塌缩。

在同一张 real 示例的渲染尺度图中，旧 V2 的列相位相对范围约为 26.0%，
V3 为 0.37%。剩余微小差异可由图像内容在特定列相位上的自然分布解释，
不再呈固定条纹模板。

## 结论

V3 同时实现了：

- 消除固定四像素尺度伪影；
- 将总体条件均值 MSE gain 从 V2 的 11.42% 提高到 51.92%；
- 保持均值与尺度严格分阶段训练；
- 建立可直接检验的平移等变性和 16 相位审计。

该结果证明 V2 伪影来自 patch 实现，而不是条件尺度本身。V3 可以替代
V2 作为后续 CSD predictor 候选，但尚未重新运行 fake detector，也不
改变 D0 v1 已冻结的 NO-GO。若进入新的检测实验，应创建独立检测协议，
不得直接覆盖 D0 v1。
