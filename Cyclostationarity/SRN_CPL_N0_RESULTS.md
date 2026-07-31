# SRN-CPL N0 解析开发审计结果

## 结论

\[
\boxed{\text{ANALYTIC LOWER BOUND NOT ESTABLISHED}}
\]

N0 在 EIT 环境中用 67.1 秒完成。它只读取了冻结 crosswalk 中 320 张 `scale_fit` 真实图、80 张 `direction_fit` 真实图，以及平移审计对其中5张真实图的重复解码；未读取任何 fake、GenImage evaluation、Chameleon 或 DDA-COCO 图像。

该结果不构成检测实验，也不解锁任何外部数据。

## 冻结主结果

| 图像级、五来源等权统计 | 点估计 | 95% bootstrap CI | 通过 |
|---|---:|---:|---:|
| marginal 到 full 的联合 NLL 增益 | 0.090820 | [0.081199, 0.100422] | 是 |
| null-only 到 full 的 range-specific NLL 增益 | -0.016227 | [-0.023694, -0.009588] | 否 |
| range-specific 条件均值 MSE 增益 | \(9.03\times10^{-8}\) | [\(-4.54\times10^{-7}\), \(6.06\times10^{-7}\)] | 否 |
| 图内打乱 range 后的 NLL 惩罚 | -0.009708 | [-0.011459, -0.007936] | 否 |

五个来源的 range-specific NLL 均值全部为负：

| 来源 | range gain | 正增益图像数 / 16 |
|---|---:|---:|
| ImageNet | -0.009485 | 7 |
| COCO | -0.030384 | 2 |
| LSUN | -0.016363 | 5 |
| Flickr2K | -0.011627 | 9 |
| DIV2K | -0.013274 | 6 |

## 成功通过的实现审计

- 三个尺度的固定自由度 Student-\(t\) EM 均在13次迭代内收敛；
- 无 scatter eigenvalue floor、无 conditional scale floor 命中；
- 最大 scatter condition number 为 60.88；
- 三尺度、递归全 phase-path 汇聚的一像素平移最大相对误差为 \(3.34\times10^{-16}\)；
- 三层嵌套因子与极端残差数值实现的独立数学审计通过。

## 失败说明了什么

N0 的 joint gain 为正，但 range gain 为负。由此可得：

\[
\text{marginal}\to\text{full 的改善}
\not\Rightarrow
\text{range 提供了额外信息}.
\]

拟合 scatter 中 range-null 的线性相关约为 \(10^{-3}\)，近似为零；收益主要来自三个 null 在同一局部纹理尺度下的重尾耦合。4维椭圆 Student-\(t\) 会让绝对 LL 值参与共享径向尺度，而真实图中绝对亮度不是可靠的高频纹理尺度，因此：

- 加入中央 range 使 held-out NLL 平均恶化；
- 图内打乱 range 反而改善 NLL；
- 条件均值没有稳定改善；
- raw PIT 明显过覆盖：50%、80%、95% central coverage 分别为 0.8279、0.9337、0.9752，说明预测分布过宽/过于集中在中心。

独立审计还定位到一个协议级的尺度问题：N0 在未标准化的 joint 坐标上做5%保迹各向同性收缩，而 range 方差远大于 null。由最终 scatter 反推，三个尺度的 null 对角项被膨胀约 `1.72–4.94×`，与 PIT 过覆盖一致。三个 EM 固定点虽然数值收敛，但原始 likelihood 分别有 `12/13`、`12/13`、`11/13` 次单调性违例；固定 shrinkage 后不能把它称为未正则的 Student-\(t\) MLE。

这不是 Nyquist 假设失败，也不是“低频对高频没有信息”。它只否定：

\[
\boxed{
\text{用单个绝对 range 系数和一个全局椭圆 GSM，}
\text{就能建立有效的 range-specific 条件算子}
}
\]

## 下一步边界

继续 N1 是合理的，因为 N1 在 N0 之前已经由研究路线定义为局部条件模型：它使用5×5 range 邻域的中心值与24个邻域差值，表达边缘、曲率和局部纹理尺度；并分别训练同构的 null-only 与 full 网络，使二者唯一差异是是否可见 range。

N1 同时改用逐尺度、仅由训练真实图拟合的 median/MAD 标准化；其 MSE 门槛在标准化 target 单位内逐尺度等权计算，避免粗尺度 raw MSE 主导汇总。这些修正针对的是 N0 已暴露的模型设定问题，不改变 N0 的正式失败判定。

N1 仍必须先通过独立真实图上的 NLL、MSE、打乱-range、来源一致性、尺度和相位门槛。若 N1 失败，应记录：

\[
\boxed{\text{Conditional range/null operator not established}}
\]

并停止该 SRN-CPL 实例，而不是根据任何 fake 结果修改 context、自由度、网络宽度或分数。

## 完整性哈希

- protocol: `d14eddcc7a1a7e36010ffff2dcabb069d59dda79ba821822850acd4e26c117c4`
- runner: `91edc82e0be99d8affb40cda190c82c92c674d881d4b673a9004126992a8e1b3`
- analytic math: `c507d3b04228412ca25dfb1d1cae209f9c9f2ea8a3e1aa6e732f71ac215e2c46`
- range/null representation: `515b98603dac154da9b6f789364ccf9b59600ec93d66029a2e8039a8cc074058`
- metrics: `42a3dad4995e9d63bf02fc85dea40a2b9fea62c318c58c13758805e7d25453bb`
- image statistics: `55ba150f57e5f62f0aa4fc6b2d0889e66b7682e052e5d0b3d9e997895c6011ee`
- generated report: `4939682ee95a33c4e1322e9fef302939a8869461b311ddab84292bfe5117f75d`
