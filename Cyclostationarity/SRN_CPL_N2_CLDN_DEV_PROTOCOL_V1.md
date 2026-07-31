# SRN-CPL N2：Target-free CLDN real-only development gate

N1 证明局部 range 对 null 预测有很强条件增益，但绝对尺度尾部揭示了一个结构问题：直接在全局标准化坐标里学习异方差，会让网络同时承担“内容活动量”和“条件形状”两件事。N2 只检验一个预先固定的修正：先用不含目标系数的局部活动量完成无量纲化，再比较 range-shape 模型与同容量 activity-only 模型。

## 1. Target-free activity

对第 (l) 层、目标 null (h_j)，固定

\[
a_j=\sqrt{\epsilon_l^2+
\frac12\operatorname{mean}(r-\bar r)^2+
\frac12\operatorname{mean}_{k\ne j}h_k^2}.
\]

(epsilon_l) 只能由 fresh `model_train` 的未正则化活动量按每层线性 (q_{0.01}) 拟合，最低值固定为 (10^{-6})。它不按来源拟合，也不能从 calibration 或 gate 修改。

网络看到的 range shape 是

\[
g_j=rac{(r_c-\bar r,\;r_{-c}-r_c)}{a_j},
\]

同时只看到 (h_{k\ne j}/a_j)，目标槽严格置零。响应为 (y_j=h_j/a_j)。若网络输出 (m_j,	au_j)，则原坐标预测为

\[
\mu_j=a_jm_j,\qquad s_j=a_j\tau_j,
\]

且

\[
\operatorname{NLL}_{raw}
=\log a_j+\operatorname{NLL}_{t_5}(y_j;m_j,\tau_j).
\]

代码单测必须同时证明：改变 (h_j) 不改变 (a_j)、输入、(mu_j) 或 (s_j)，并且这四者对 (h_j) 的梯度严格为零。

## 2. 公平对照

训练两套完全同构、同初始化、同优化顺序的 Student-t 因子：

- `A`：activity-only；保留 (a_j)、observed siblings、target/level one-hot，但把 25D (g_j) 置为精确零；
- `F`：保留完整 (g_j)。

两者均为 `34-64-64-1` 的均值分支和尺度分支，(	au=operatorname{softplus}(u)+10^{-3})，自由度固定为 5。因为 `A` 与 `F` 共用同一个 (a_j)，NLL 差中的 (log a_j) 精确抵消，条件增益不能由活动量尺度差伪造。

## 3. Fresh-real development split

只使用已经锁定且排除历史 near-duplicate 的 fresh-real manifest：

- model train：五来源各 64 张；
- manifest 的 `conditional_gate` 五来源各 32 张，按固定 SHA-256 key 在来源内排序；前 16 张作为 calibration，后 16 张作为 conditional gate。

所有图像都是真实图，且三个角色在路径、内容哈希和 parent pHash 审计下互斥。训练使用 stride 8；calibration/gate 为控制试验时间使用预注册 stride 2。

## 4. 两组同时通过的门槛

条件算子必须在 image-level、source-stratified bootstrap 下同时满足：

\[
\operatorname{LowerCI}_{95\%}(\mathrm{NLL}_A-\mathrm{NLL}_F)>0,
\]

\[
\operatorname{LowerCI}_{95\%}(\mathrm{MSE}_A-\mathrm{MSE}_F)>0,
\]

五个来源的 NLL gain 均为正，且每来源至少 10/16 张图为正。

随后原样保留 N1b 的 scale-conditional NCRE 门槛。分箱仍由 calibration 上的 F raw predicted scale 固定为 (q_{0.50},q_{0.90},q_{0.99})，empirical (|z_F|) 阈值在独立 gate 上迁移；`A` 与 `F` 使用完全相同的 F-scale strata。所有 NCRE 上限、改善方向、support 和 finite/floor 条件都必须同时通过，不放宽尾箱。

## 5. 决策边界

成功标签仅为：

\[
\boxed{\text{TARGET FREE CLDN OPERATOR ESTABLISHED DEV ONLY}}.
\]

它只允许下一步在任何目标评估之前冻结独立的 image score。它不是检测 AUROC，也不允许读取任何合成图或外部 zero-shot 测试图。失败则停止当前 CLDN 参数化，不能针对目标数据修改活动量、网络、分箱或阈值。
