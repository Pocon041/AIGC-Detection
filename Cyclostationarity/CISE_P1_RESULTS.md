# CISE-P1 条件创新谱算子：设计、确认与边界

_Cyclostationarity 项目研究记录 — 2026-07-30_

---

## 📋 结论摘要

本轮没有继续扩大假图分类器，而是重新定义检测对象：条件均值
\(\widehat\mu(L)\) 负责可预测的高频结构，条件尺度
\(\widehat s(L)\) 负责不可确定纹理的能量包络；检测器分析标准化创新场

\[
r_k(u)=\frac{H_k(u)-\widehat\mu_k(L)(u)}
{\widehat s_k(L)(u)}.
\]

最终冻结的 CISE-P1 由两个低自由度分支等权组成：

\[
S_{\mathrm{CISE}}(x)
=
\frac12S_{\mathrm{cond}}(x)
+
\frac12S_{\mathrm{tail}}(x).
\]

它在 GenImage-Tiny 六生成器开发集上达到 **0.7715
Macro-AUROC**，最低生成器为 0.6617；在冻结后才选择的全新 Chameleon
512 real + 512 fake 上达到 **0.6283 AUROC**，95% bootstrap CI 为
[0.5940, 0.6619]，通过预注册确认门槛。

这个结果证明了一个中等强度、可重复的开放域信号，但没有证明统一生成
机制，更没有证明 U-Net 或奈奎斯特因果链。

## 🔬 算子与实验流程

```mermaid
flowchart LR
    accTitle: CISE Detection Pipeline
    accDescr: Frozen real-only conditional predictor produces innovation fields, which feed a stable conditional projection and an analytic spectral-tail branch before fixed real-only calibration and untouched-domain evaluation

    image_in([📥 Input image]) --> codec[⚙️ Common Q75 view]
    codec --> predictor[🧠 Real-only predictor]
    predictor --> innovation[🔬 Innovation field]
    innovation --> conditional[📊 Stable conditional projection]
    codec --> spectral[📈 Spectral-tail shape]
    conditional --> fusion[🔗 Equal fusion]
    spectral --> fusion
    fusion --> calibration[🎯 Fixed real calibration]
    calibration --> evaluation([✅ Frozen evaluation])

    classDef input_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef decision_style fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef success_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class image_in input_style
    class codec,predictor,innovation,conditional,spectral,fusion process_style
    class calibration decision_style
    class evaluation success_style
```

### 为什么不再要求条件均值“看起来锐利”

随机草地、毛发和细纹的高频符号不能由低频唯一决定，因此 MSE 最优条件
均值可以接近零。真正可预测的是局部高频能量和不确定性。CISE 在
\(16\times16\) 区域内计算

\[
e_{k,p}
=
\log\left(
\frac1{|p|}
\sum_{u\in p}r_k(u)^2+\varepsilon
\right),
\]

再保留每个子带的中位数、IQR、上尾、CVaR、跨子带能量相关、多滞后
有符号残差相关，以及创新能量与低频梯度、预测尺度的关系。因此它直接
检验“低频条件下的高频统计是否正常”，而不是检验重建图是否锐利。

### 稳定条件投影

P0 的 247 维全特征 GroupDRO 在 GenImage 和 DDA 上有效，却在
Chameleon 上方向反转。P1 因此不拟合假图分类器，只保留同时满足下列
训练期规则的条件特征 \(j\)：

\[
\begin{aligned}
\max_{s\in\{\mathrm{ImageNet,LSUN,COCO}\}}
\left|
\frac{\operatorname{Med}_s(f_j)-c_j}{d_j}
\right|
&\leq 1,\\
\operatorname{sign}(\Delta_{g,j})
&=\operatorname{sign}(\Delta_{g',j}),
\quad\forall g,g',\\
\min_g|\Delta_{g,j}|&\geq0.1.
\end{aligned}
\]

其中 \(c_j,d_j\) 是三种真实来源的 pooled median 和 MAD，
\(\Delta_{g,j}\) 是第 \(g\) 个 GenImage 训练生成器的 robust
fake-minus-real median effect。规则固定选出 40 个特征，权重为

\[
w_j
\propto
\operatorname{sign}(\Delta_{g,j})
\min\left(\min_g|\Delta_{g,j}|,1\right).
\]

DDA 标签、GenImage 开发标签和 Chameleon 标签都不参与该投影。

### 解析谱尾

统一 Q75 后对亮度图计算径向 log-power spectrum，在
\(\rho\in[0.06,0.32]\) 拟合幂律基线，再计算高频尾相对中高频的谱形。
当前本地数据中 fake 的该量总体更低，因此冻结方向为其相反数。

这与近期工作强调“谱尾相对幂律的偏离，而非全高频统一增减”一致，但
本地观察方向不能直接等同于其所报告的 spectral-tail uplift，尤其因为
JPEG、裁剪和数据来源都会改变谱形。[^1][^2]

## 📊 P0 结构筛查

P0 在任何新 Chameleon 图像被读取前固定了四个分数。所有分数均通过
三来源真实留出门槛，但开放域表现差异明显。

| 分数 | GenImage Macro | GenImage 最低 | DDA Macro | Chameleon |
|---|---:|---:|---:|---:|
| \(T_{\mathrm{open}}\) | 0.6635 | 0.4794 | 0.4887 | 0.5842 |
| \(S_{\mathrm{tail}}\) | 0.7542 | 0.6298 | 0.5290 | 0.6366 |
| \(S_{\mathrm{direction}}\) | 0.7620 | 0.7087 | 0.6166 | 0.4551 |
| \(T_{\mathrm{hybrid}}\) | 0.7544 | 0.6453 | 0.5665 | 0.5793 |

最关键的负结果是：

\[
\boxed{
\text{全特征 GroupDRO 提高源内最坏域，不保证未见真实来源迁移}
}
\]

其最终环境权重主要集中在 DDA 的 FLUX.1 和 SDXL-VAE，说明最坏组优化
被最困难的对齐重建域主导，无法自动学习完整生成图的开放域不变量。

## 🧪 P1 冻结开发结果

CISE-P1 的规则、40 个特征、方向、权重、等权融合和阈值先写入模型
哈希，之后才生成新 Chameleon 清单。

### GenImage 强制报告

| 生成器 | AUROC |
|---|---:|
| ADM | 0.7906 |
| GLIDE | 0.9695 |
| Midjourney | 0.7783 |
| SD-v1.5 | 0.7330 |
| VQDM | 0.6617 |
| Wukong | 0.6959 |
| **Macro** | **0.7715** |
| **Minimum** | **0.6617** |

### 真实图与 DDA 边界

三来源 real-only heldout 总体 FPR 为 2.50%，ImageNet、LSUN 和
COCO-train 分别为 4.69%、0% 和 1.56%。固定阈值为 1.9396。

DDA Macro-AUROC 为 0.5462，最低来源为 0.4947。CISE-P1 因而不是
D2b 的替代品：D2b 保留对齐 VAE 重建方向，CISE-P1 追求完整生成图与
真实来源变化下的稳定性。

## ✅ 全新 Chameleon 确认

新清单排除了 4,754 个此前使用过的 Chameleon 路径及内容哈希。选择时
没有读取任何分数，共冻结 512 real 和 512 fake。

| 指标 | CISE-P1 |
|---|---:|
| AUROC | **0.6283** |
| 95% CI | [0.5940, 0.6619] |
| Average precision | 0.6140 |
| 固定阈值 FPR | 11.33% |
| 固定阈值 TPR | 22.27% |
| Balanced accuracy | 0.5547 |

四项预注册门槛全部通过：

- AUROC \(>0.62\)
- AUROC 下置信界 \(>0.58\)
- 固定阈值 balanced accuracy \(>0.55\)
- 固定阈值 real FPR \(<0.15\)

确认成立的结论是“该固定分数在同一聚合 Chameleon 来源的新样本上仍有
中等排序信号”。Chameleon 没有生成器元数据，因此不能报告或声称
generator-macro 泛化。

## 🔍 配对基线与分支审计

冻结 E0 在同一批新图上的 AUROC 为 0.6005，CISE-P1 的点估计提高
0.0278。配对 bootstrap 95% CI 为
[-0.0007, 0.0572]，略跨越零，因此不能宣称 CISE 已统计显著优于 E0。

| 分数 | 新 Chameleon AUROC |
|---|---:|
| 稳定条件投影 \(S_{\mathrm{cond}}\) | 0.6146 |
| 解析谱尾 \(S_{\mathrm{tail}}\) | **0.6293** |
| 等权 CISE-P1 | 0.6283 |
| 冻结 E0 | 0.6005 |

条件投影和谱尾在 real、fake 中的相关均约为 0.73。等权融合相对单独谱尾
的差为 -0.0010，95% CI 为 [-0.0141, 0.0123]；它没有提供可确认的额外
增益。融合相对单独条件投影提高 0.0137，95% CI 为
[0.0004, 0.0280]。这些比较均为看到主确认结果后的探索性审计，不改变
预注册 PASS。

## 💡 科学解释

当前证据支持三个层次不同的判断：

1. 谱形曲率比总高频能量稳定。GenImage 与两批 Chameleon 上，简单的
   tail-minus-mid 方向都保持一致。
2. 条件创新场含有开放域信号。只使用来源稳定、六生成器同向的条件特征，
   在新 Chameleon 上仍达到 0.6146。
3. 两种信号高度重叠。当前条件分支没有在谱尾之上形成独立增益，因此
   不能把 0.6283 全部归因于条件预测。

基于 patch 的局部检测有助于减少语义捷径，已有跨场景研究也报告了类似
动机。[^3] 但 CISE 的局部统计作用于条件创新场，而不是直接训练 RGB
patch 分类器。

## ⚠️ 尚未解决的问题

- 固定阈值在多来源 real gate 上 FPR 为 2.5%，到新 Chameleon 升至
  11.33%，说明开放世界的真实来源偏移仍未解决
- GenImage 0.7715 低于此前源内监督 SCPG-v4 的 0.8279，泛化提升仍以
  部分源内性能为代价
- DDA 0.5462 证明完整生成与对齐 VAE 重建需要不同的辅助分支
- 统一 Q75 控制了容器历史，却不能证明对其他压缩率、resize 或截图链路
  稳健
- 当前结果是 Chameleon 聚合来源内的新样本确认，不是第三个独立数据集
  的 source-shift 确认

下一轮最值得做的是把单一谱尾标量扩展为预先正交化的径向谱形残差向量，
并加入局部 DCT 尾部分布；仍采用真实来源稳定性与跨生成器同向规则，而
不是训练更大的假图分类器。该设计必须在另一批全新 Chameleon 或第三方
来源上确认。

## 📁 可复现产物

- `cise_p0_protocol.json`
- `cise_p1_protocol.json`
- `cyclo_pilot/innovation_spectrum.py`
- `outputs/cise_p0/report.md`
- `outputs/cise_p1/report.md`
- `outputs/cise_p1/model.npz`
- `outputs/cise_p1/chameleon_manifest.json`
- `outputs/cise_p1_chameleon_confirmation/report.md`
- `outputs/cise_p1_chameleon_confirmation/paired_audit.json`
- `sources/research_operator_redesign_20260730.md`

## 🔗 References

[^1]: Li, X., Zhang, J., Li, Y., Cao, Y., & Wang, W. (2026). “Spectral Tail Auxiliary Learning for AI-Generated Image Detection.” _arXiv_. https://arxiv.org/abs/2605.22751

[^2]: Dzanic, T., Shah, K., & Witherden, F. (2020). “Fourier Spectrum Discrepancies in Deep Network Generated Images.” _NeurIPS 2020_. https://proceedings.neurips.cc/paper_files/paper/2020/hash/1f8d87e1161af68b81bace188a1ec624-Abstract.html

[^3]: Zheng, C., Lin, C., Zhao, Z., Wang, H., Guo, X., Liu, S., & Shen, C. (2024). “Breaking Semantic Artifacts for Generalized AI-generated Image Detection.” _NeurIPS 2024_. https://proceedings.neurips.cc/paper_files/paper/2024/hash/6dddcff5b115b40c998a08fbd1cea4d7-Abstract-Conference.html
