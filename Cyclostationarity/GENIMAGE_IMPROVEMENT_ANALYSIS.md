# GenImage 指标提升：SCPG-v2 与条件增益专家混合

## 一、结果总览

本轮目标是保持“低频条件预测高频”的核心解释，同时提高 GenImage-Tiny
上的检测表现。所有主实验均使用统一的 Q75、4:2:0 JPEG roundtrip，
没有使用 native JPEG/PNG 容器差异作为额外输入。

六个原生分辨率满足 \(256\times256\) 的生成器结果如下：

| 算子 | 六生成器 Macro-AUROC |
|---|---:|
| 径向 \(T_{GMN}\) | 0.6826 |
| 径向 \(T_{GM}\) | 0.7260 |
| 冻结 SCPG-v1 | 0.7261 |
| 单方向 SCPG-v2 | 0.7540 |
| SCPG-v2 + 径向 \(T_{GM}\) | 0.7687 |
| 条件增益 max-experts | **0.7794** |
| 手工局部分位数模型 | 0.7324 |

最佳 max-experts 的 95% bootstrap CI 为：

\[
[0.7370,0.8188].
\]

分生成器结果：

| 生成器 | AUROC | AP | Balanced accuracy |
|---|---:|---:|---:|
| VQDM | 0.6954 | 0.6767 | 0.5977 |
| SD-v1.5 | 0.7665 | 0.7079 | 0.6406 |
| Wukong | 0.7017 | 0.6642 | 0.6289 |
| ADM | 0.7708 | 0.7315 | 0.6445 |
| GLIDE | 0.9616 | 0.9412 | 0.9258 |
| Midjourney | 0.7805 | 0.8164 | 0.7383 |
| Macro | **0.7794** | **0.7563** | **0.6960** |

## 二、严格数据划分

SCPG-v2 使用：

- train real：256；
- 每个生成器 train fake：256；
- val real：128；
- 每个生成器 val fake：128。

val 路径排除了先前 CRW、CPG confirmation 和 codec-history 实验使用过的
路径；real 还排除了 predictor train、validation、white 和 calibration
使用过的文件名。

候选特征、正则强度和模型类型只通过 train split 内
leave-one-generator-out 选择。最终模型使用前 192 个训练样本拟合，后 64
个训练样本固定阈值，然后才读取 val 特征。

本地 BigGAN fake 全部为 \(128\times128\)，不满足冻结 predictor 的
\(256\times256\) 无 resize 规则。协议在任何特征提取前停止并修订为
v2.1；BigGAN 未通过单独放大加入主结果。若要加入 BigGAN，应训练独立
128 分辨率 predictor 或真正的多分辨率 predictor。

## 三、SCPG-v2 为什么提高

单方向 SCPG-v2 的分数为：

\[
S_{\mathrm{v2}}(x)
=
w^\top z_{GM}(x)+b,
\]

其中 \(w\) 由六生成器 train split 上的强正则 Logistic Regression
估计。train 内交叉验证选择 \(C=0.01\)，没有选择 NLL 或平方特征。

主要权重为：

\[
\begin{aligned}
w_{j2_H}&=-0.2303,\\
w_{j2_V}&=-0.1853,\\
w_{j1_H}&=-0.1023,\\
w_{j1_D}&=+0.0703.
\end{aligned}
\]

这说明监督训练后的稳定方向不同于初始 v1 的对角主导方向。核心证据变成：

> 生成图在中尺度水平/垂直子带中，条件预测相对无条件基线的改善方向与
> 自然图像不同。

SCPG-v2 相对 v1：

\[
\Delta\operatorname{MacroAUC}=+0.0279.
\]

## 四、有符号与径向证据为什么互补

径向分数：

\[
T_{GM}(x)\approx\frac1K\sum_k z_k(x)^2
\]

擅长检测任意方向的强异常；有符号分数：

\[
S_{\mathrm{v2}}(x)=w^\top z(x)
\]

擅长保留共享 fake-minus-real 方向。

train 内选择的融合为：

\[
S_{\mathrm{fusion}}
=
0.5
\frac{S_{\mathrm{v2}}-\mu_{S,r}}{\sigma_{S,r}}
+
0.5
\frac{\log(1+T_{GM})-\mu_{T,r}}{\sigma_{T,r}}.
\]

它把 Macro-AUROC 提高到 0.7687。典型互补为：

- ADM：SCPG-v2 为 0.7778，径向 \(T_{GM}\) 为 0.5927；
- Midjourney：SCPG-v2 为 0.7247，径向 \(T_{GM}\) 为 0.8264。

因此不存在一个对所有生成器都最优的单一线性方向。

## 五、条件增益专家混合

每个训练生成器学习一个条件增益方向：

\[
s_g(x)=
\frac{
d_g^\top z_{GM}(x)-\mu_{g,r}
}{
\sigma_{g,r}
}.
\]

最终分数无需知道测试图的生成器：

\[
\boxed{
S_{\mathrm{MoE}}(x)=\max_g s_g(x)
}.
\]

train 内交叉验证选择：

- expert \(C=0.1\)；
- `max` 聚合；
- 不加入径向分数。

六个方向大致形成两个模式簇：

1. VQDM–Midjourney–ADM，方向余弦约为 0.75–0.94；
2. SD-v1.5–Wukong–GLIDE，方向余弦约为 0.60–0.82。

max-experts 的优势来自覆盖多个共享条件失配模式，而不是要求所有生成器
沿单一方向偏移。

## 六、被拒绝的改进

### 6.1 NLL 与平方扩展

候选包括：

\[
[z_{GM},z_{NLL}]
\]

以及：

\[
[z_{GM},z_{NLL},z_{GM}^2,z_{NLL}^2].
\]

train 内最佳仍是只使用九维 \(z_{GM}\) 的 Logistic Regression。
GMNQ 的交叉生成器结果更差，部分无正则 LDA 甚至有生成器 AUC 低于
0.5。

结论是：当前不应继续堆叠 NLL、变分 latent 或高阶全图特征。

### 6.2 手工局部分布

对 \(16\times16\) 和 \(32\times32\) patch 计算：

\[
g_{k,p}
=
\log
\frac{
\operatorname{MSE}_{\mathrm{cond},k,p}+\epsilon
}{
\operatorname{MSE}_{\mathrm{uncond},k,p}+\epsilon
},
\]

再汇总 q10、q50、q90 和 IQR。train 内选择了全局与两个局部尺度联合
模型，交叉验证 Macro-AUC 为 0.7535，但 val 只有 0.7324。

这说明独立分位数破坏了 patch 间及子带间的联合结构，并产生了
second-stage overfitting。该手工局部路线停止。

## 七、如何进一步超过 0.80

### 优先级 1：扩大真实图条件预测器训练

当前 V3 predictor 只使用冻结 real split 的前 128 张训练图。虽然 real
gate 已通过，但其自然图像条件关系估计仍可能不够稳定。

下一版建议：

- 使用 768–1024 张、严格排除 val 的 canonical ImageNet real；
- 保持架构、损失、SWT 和输入分辨率不变；
- 先要求独立 real validation 上条件 MSE gain 与 NLL gate 提升；
- predictor gate 通过后，原样重算九维 GM 和 max-experts。

这是当前最可能同时提高 VQDM、Wukong 和阈值稳定性的改进。

### 优先级 2：两簇而非六个独立专家

用 train-only 专家方向余弦自动聚类，拟合两个或三个 cluster expert：

\[
S(x)=\max_c d_c^\top z_{GM}(x).
\]

它可能减少六专家 max 带来的真实图极值偏差，提高 balanced accuracy。
聚类数必须通过 nested generator CV 固定，并使用新 validation split
确认，不能继续在当前 val 上选择。

### 优先级 3：保留联合结构的 patch-set 模型

局部分位数失败不等于局部信息不存在。更合理的是把每个 patch 的九子带
增益作为一个联合向量：

\[
v_p=[g_{1,p},\ldots,g_{9,p}],
\]

使用共享小 MLP 和 permutation-invariant pooling：

\[
S(x)
=
\operatorname{LSE}_{p}
\left[
f_\theta(v_p)
\right].
\]

它保留“同一局部位置的跨子带关系”，参数量可控制在一万以内，并能输出
patch heatmap。但必须使用新的 train/validation 划分，否则会重复使用
当前 val。

### 优先级 4：多变换一致性，而不是 native codec 特征

训练时同时构造 Q75、Q90、JPEG95 和轻度 resize 视图，要求：

\[
S(T_1x)\approx S(T_2x).
\]

这样可能提高真实应用稳健性。直接加入 native JPEG/PNG 视图虽然很可能
提高 GenImage 分数，但会重新利用容器历史，不应作为主结果。

## 最终判断

\[
\boxed{
\text{当前可信最佳 GenImage Macro-AUROC}=0.7794
}
\]

\[
\boxed{
\text{主要突破}= \text{单方向}\rightarrow\text{互补融合}
\rightarrow\text{多方向条件增益字典}
}
\]

\[
\boxed{
\text{下一步首选}= \text{扩大 real-only predictor 训练后重算 MoE}
}
\]

## 八、1K-real predictor 扩展结果

上述最高优先级实验已经完成。保持 SWT、网络结构、损失和 detector
样本不变，将 predictor 的真实训练图从 128 张扩大到 1000 张后，真实图
条件均值增益从 0.5192 提升到 0.7574，相关性从 0.7229 提升到
0.8719。

新全局 GMNQ detector 的同路径 GenImage Macro-AUROC 达到 **0.8279**；
相对旧全局 detector 的配对提升为 **+0.0739**，95% CI 为
**[+0.0375, +0.1092]**。在剩余未使用图像上的冻结确认 Macro-AUROC
为 **0.8166**，95% CI 为 **[0.7612, 0.8694]**。

因此旧结论 0.7794 已被更新。完整协议、结构审计和确认边界见
`SCPG_V4_1K_RESULTS.md`。

\[
\boxed{
\text{当前可信最佳开发结果}=0.8279,\qquad
\text{未使用图像确认}=0.8166
}
\]
