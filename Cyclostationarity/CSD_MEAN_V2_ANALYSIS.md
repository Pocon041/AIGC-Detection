# CSD conditional-mean V2 real-only pilot

## 目的

D0 v1 的高频条件均值可视化接近空白。V2 只回答一个问题：该现象主要
来自低频对 signed high-frequency 的不可识别性，还是来自全局平均池化
与联合异方差 NLL 造成的均值欠拟合。

V2 是独立机制 pilot，不回写或替换 D0 v1，也没有重新读取 fake AUROC。

## 改动

- 删除 `AdaptiveAvgPool2d(1)`，在完整 \(16\times16\) 网格上保留空间
  对齐特征，再中心截取对应 \(4\times4\) 高频区域。
- 以无条件子带均值为精确初始化，预测标准化条件残差。
- 第一阶段只使用 per-subband standardized MSE 学习均值。
- 只有均值的 paired real-image bootstrap 置信区间通过后，才冻结均值并
  用完整 Gaussian NLL 训练独立尺度头。
- 快速 pilot 沿用 D0 的 256/64 张 real train/validation 图像拆分，每图
  每子带只取 4 个预先固定的位置。

## 均值结果

| 指标 | D0 v1 | spatial mean V2 |
|---|---:|---:|
| Relative MSE gain | 约 1.11% | 11.42% |
| Signed component correlation | 约 0.09 | 0.343 |
| Predicted/target component RMS | 约 15% | 28.95% |

V2 的绝对 MSE gain 为 \(8.73\times10^{-5}\)，paired image-bootstrap
95% CI 为：

\[
[4.97\times10^{-5},\,1.30\times10^{-4}].
\]

置信区间下界大于零，因此 spatial conditional mean 已在独立真实验证集
上建立。最佳 epoch 为 8，且到冻结的最后一轮仍在改善。

增益存在明显子带差异：`j2_V`、`j3_H`、`j3_V` 的相对 MSE gain 分别约
24.83%、20.60%、22.50%；三个 diagonal 子带基本没有可靠均值增益。
这说明低频能够预测部分方向性边缘的符号与相位，但对对角细节仍主要提供
尺度信息。

## 解耦尺度结果

冻结均值后，尺度头得到：

\[
\Delta\mathrm{NLL}_{\mathrm{cond-uncond}}=-0.07115,
\]

95% CI 为：

\[
[-0.08288,\,-0.05955].
\]

尺度阶段没有改变均值 MSE。标准化残差满足
\(\mathbb E[r]=0.0212\)、\(\mathbb E[r^2]=0.8480\)。当前尺度略偏保守，
但 NLL 改善稳定成立。

## 结论

原先的近空白均值图不能主要归因于“真实条件均值必然为零”。全局池化和
联合 NLL 确实显著压制了均值学习。空间对齐与两阶段训练是有效修正。

与此同时，V2 仍不是 sharp high-frequency reconstruction：条件均值只
恢复可由低频确定的方向性轮廓，随机纹理和相位不确定部分仍应由条件尺度
表示。该结果只授权后续扩大 real-only mean pilot；它本身不改变 D0 v1
的 fake-test NO-GO，也不能直接授权 D1。
