# SRN-CPL N1b：固定算子的 real-only 条件校准门槛

N1 按冻结规则失败，不能追认。只读审计同时表明，唯一失败项 `s>=20` 并非数值饱和：N 与 F 都产生连续、有限的大尺度尾部，而且该尾部不驱动条件 NLL 增益。N1b 因而不改模型，而是把尺度审计改成它真正应该回答的问题：

> 冻结 F 输出的概率尺度，在独立真实图上经过 scale-conditional empirical calibration 后是否可迁移；range context 是否使 raw PIT calibration 稳定地优于 null-only N？

## 数据隔离

冻结 checkpoint 仍只来自 `scale_fit`。N1 conditional gate 使用过 `direction_fit`。N1b 使用此前未被 N1 读取的两个角色：

- calibration：每来源全部 16 张 `intervention_gate`；
- gate：每来源 32 张 `predictor_gate` 候选中，按协议固定 SHA-256 key 排序取前 16 张。

两个角色的有序内容摘要写入 JSON。runner 必须在解码前验证来源计数、标签、路径/内容唯一性、与 N1 两角色不重叠，以及选择摘要。

## 固定模型与条件分箱

原样加载 N1 checkpoint 中的 N、F 与 robust standardizer，不创建 optimizer，不允许参数更新。每个 token 保留：

\[
z_N=\frac{n_j-\mu_N}{s_N},\qquad
z_F=\frac{n_j-\mu_F}{s_F}.
\]

对每个 `level × target`，仅用 calibration 的 F predicted scale 固定四个分箱：

\[
[-\infty,q_{0.50}),\ [q_{0.50},q_{0.90}),\
[q_{0.90},q_{0.99}),\ [q_{0.99},+\infty)
\]

对应 operational edges 为 `[-∞, q50, q90, q99, +∞]`；calibration 的最小值和最大值只作审计，gate 超界值进入首尾箱，不能删除。

在每个分箱中，以 calibration 的 \(|z_F|\) empirical CDF 固定 nominal 50%、80%、95% 的临界值。gate 中 F 的 empirical coverage 由同一临界值计算。N/F raw coverage 都使用 Student-t(df=5) 理论临界值，并且放在相同的 F-scale strata 中比较，避免两个模型通过不同分箱改变任务难度。

## 无量纲校准误差

对所有 level、target、bin、coverage 等权，来源先分别池化 token，再五来源等权：

\[
\operatorname{NCRE}
=
\sqrt{
\operatorname{mean}_{c,\alpha}
\frac{(\widehat C_{c,\alpha}-\alpha)^2}
{\alpha(1-\alpha)}
}.
\]

NCRE 将覆盖误差表示为 Bernoulli 内禀标准差的比例。`0.10` 对应预先定义的小标准化偏离，而不是从本实验结果选择的百分点阈值。最高 1% scale bin 使用相同 `0.10`，不对尾部放宽；最坏来源允许 `0.15`，但仍要求五个来源的 raw F-vs-N 改善方向全部为正。

bootstrap 单位为图像，在每个来源内部重采样 16 张图，再汇总 hit/count；禁止把数百万空间 token 当作独立样本。

## 同时通过的门槛

1. empirical F NCRE 的 95% 上界 `<0.10`；
2. empirical F 最高尺度箱 NCRE 的 95% 上界 `<0.10`；
3. empirical F 最坏来源 NCRE 的 95% 上界 `<0.15`；
4. `NCRE_raw_N-NCRE_raw_F` 的 95% 下界 `>0`，且五来源 point estimate 全部 `>0`；
5. `NCRE_raw_F-NCRE_empirical_F` 的 95% 下界 `>0`；
6. calibration/gate 支持量、严格递增分箱与 empirical thresholds、finite、scale-floor 全部通过。

失败标签固定为：

\[
\boxed{\text{SCALE CONDITIONAL CALIBRATION NOT ESTABLISHED}}
\]

通过也只能称为 development real-only calibration gate 通过；它不解锁 GenImage 或 Chameleon。下一步仍必须另建 content-disjoint formal real-only 协议。
