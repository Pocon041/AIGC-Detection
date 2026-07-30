# CISE-P2/P3：从频谱描述到条件频谱创新

_Cyclostationarity 项目研究记录 — 2026-07-30_

## 结论

本轮得到一个清晰的正负对照：

\[
\boxed{
\text{更细的无条件频谱描述没有跨域成功；}
\quad
\text{低频内容条件化后的局部频谱创新获得了可重复提升。}
}
\]

CISE-P2 将全局径向曲率、方向各向异性、局部 DCT 分布、高频有效自由度
和抗混叠响应组成固定五分支算子，但开发结果为 No-Go。CISE-P3 改为在
patch 级学习真实图的条件均值
\(\mathbb E[H\mid L]\)，再检测标准化创新，并与冻结谱尾分支做固定
smooth-max。P3 在 GenImage-Tiny 上达到 **0.7839 Macro-AUROC**，
在冻结后新抽取的 Chameleon 512 real + 512 fake 上达到
**0.6928 AUROC**，95% CI 为 **[0.6598, 0.7249]**。

## 从 P2 失败到 P3 成功

```mermaid
flowchart LR
    accTitle: From unconditional spectral description to conditional spectral innovation
    accDescr: The failed P2 operator directly summarizes spectral degrees of freedom, while P3 predicts patch-level high-frequency statistics from low-frequency context and detects the remaining innovation

    input([Input image]) --> p2[Unconditional spectral DOF]
    p2 --> shift[Content and source shift]
    shift --> nogo([P2 No-Go])

    input --> patches[16x16 patches]
    patches --> low[Low-frequency context L]
    patches --> high[High-frequency statistics H]
    low --> predictor[Real-only conditional predictor]
    predictor --> residual[Standardized H minus predicted mean]
    high --> residual
    residual --> cond[Stable conditional expert]
    input --> tail[Frozen spectral-tail expert]
    cond --> fusion[Fixed smooth maximum]
    tail --> fusion
    fusion --> confirm([P3 independent confirmation])

    classDef input_style fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    classDef process_style fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef fail_style fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef success_style fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    class input input_style
    class p2,shift,patches,low,high,predictor,residual,cond,tail,fusion process_style
    class nogo fail_style
    class confirm success_style
```

P2 的关键问题不是维度不足，而是把内容引起的真实频谱变化当成了异常。
在旧 Chameleon 上，真假图的 P2 分数都相对内部真实参考整体上移。
五分支诊断进一步表明：

| P2 分支 | GenImage Macro | DDA | Chameleon |
|---|---:|---:|---:|
| 全局径向曲率 | 0.7127 | 0.5096 | 0.5379 |
| 方向各向异性 | 0.5000 | 0.5000 | 0.5000 |
| 局部 DCT 分布 | **0.7597** | 0.5273 | 0.5554 |
| DCT 有效自由度 | 0.6459 | 0.5299 | 0.4716 |
| 抗混叠响应 | 0.6923 | **0.5417** | **0.6108** |
| **P2 五分支等权** | **0.7472** | **0.5340** | **0.5692** |

方向分支没有一个坐标能同时满足三个真实来源稳定和六个 GenImage
生成器同向，因而固定贡献为零。这反驳了“固定方向棋盘格是统一可检测
机制”的强假设。局部 DCT 在 GenImage 有效，但不经内容条件化时仍然
难以迁移。

## P3 算子

### Patch 级条件预测

统一 Q75 后，将亮度图分成不重叠的 \(16\times16\) patch。每个 patch
构造 19 维低频上下文 \(L_p\)，包括亮度、局部对比度、归一化低频 DCT、
中低频能量比和梯度方向性。高频目标 \(H_p\in\mathbb R^5\) 为：

1. tail-minus-mid log energy；
2. ultratail-minus-mid log energy；
3. 高频能量占比 logit；
4. 高频归一化熵；
5. top-10% 高频集中度。

真实图条件预测器为固定的 \(19\!-\!64\!-\!64\!-\!5\) MLP：

\[
\widehat\mu_\theta(L_p)
=
\operatorname{MLP}_\theta(L_p).
\]

它只使用 128 ImageNet、128 LSUN 和 128 COCO-train 真实图训练，损失为
robust-standardized 目标上的 SmoothL1；不使用 fake，不搜索结构或训练
轮数。

前置 real-only gate 比较

\[
\operatorname{MSE}
\left(H,\widehat\mu_\theta(L)\right)
\quad\text{和}\quad
\operatorname{MSE}(H,\mu_0).
\]

五个目标全部改善，总体相对 MSE 降低 **74.60%**。这说明低频无法
预测逐像素随机纹理的具体符号，但能有效预测局部高频分布的条件均值。

### 条件创新与图像分数

对真实参考残差再次中心化和 MAD 标准化：

\[
r_p
=
\frac{
H_p-\widehat\mu_\theta(L_p)-c_r
}{
d_r
}.
\]

每张图从 \(r_p\) 提取 45 个固定统计量：五个坐标各六个边际统计、五个
空间邻接相关和十个跨目标相关。之后沿用 P1 的低自由度稳定规则，只保留：

\[
\begin{aligned}
\max_s |\operatorname{Med}_s(f_j)-c_j|/d_j &\le 1,\\
\operatorname{sign}(\Delta_{g,j})&=
\operatorname{sign}(\Delta_{g',j}),\quad\forall g,g',\\
\min_g|\Delta_{g,j}|&\ge0.1.
\end{aligned}
\]

规则固定选出 17 个坐标，组成
\(S_{\mathrm{condlocal}}\)。最终分数没有拟合路由器，而是与冻结 P1
谱尾做 \(\beta=1\) smooth-max：

\[
S_{\mathrm{P3}}
=
\log\left(
e^{S_{\mathrm{condlocal}}}
+
e^{S_{\mathrm{tail}}}
\right)
-
\log 2.
\]

该结构允许任一机制提供异常证据，同时避免根据目标域标签学习专家权重。

## 开发结果

| 数据 | 条件局部 | 冻结谱尾 | P3 |
|---|---:|---:|---:|
| GenImage Macro | 0.7811 | 0.7542 | **0.7839** |
| GenImage 最低生成器 | **0.6799** | 0.6298 | 0.6664 |
| DDA Macro | 0.5184 | **0.5290** | 0.5251 |
| 旧 Chameleon | **0.6996** | 0.6366 | 0.6915 |

GenImage 六生成器结果为：

| 生成器 | P3 AUROC |
|---|---:|
| ADM | 0.8339 |
| GLIDE | 0.9688 |
| Midjourney | 0.7695 |
| SD-v1.5 | 0.7666 |
| VQDM | 0.6664 |
| Wukong | 0.6985 |
| **Macro** | **0.7839** |

三来源 real-only heldout 总体 FPR 为 2.81%，ImageNet、COCO-train 和
LSUN 分别为 5.47%、1.56% 和 0%。冻结阈值为 2.3964。

## 独立 Chameleon 确认

确认协议在模型、17 维投影、smooth-max、阈值和门槛全部冻结后建立。
新清单排除了此前 5,778 个 Chameleon 路径及内容哈希，再无放回地选择
512 real 和 512 fake；选择过程中读取分数为零。

| 指标 | P3 确认结果 |
|---|---:|
| AUROC | **0.6928** |
| 95% bootstrap CI | **[0.6598, 0.7249]** |
| Average precision | 0.6804 |
| 固定阈值 real FPR | 9.38% |
| 固定阈值 fake TPR | 28.13% |
| Balanced accuracy | 0.5938 |

四项预注册门槛全部通过。开发 AUROC 0.6915 与确认 AUROC 0.6928 几乎
一致，是当前最重要的复现证据。

同图分支审计为：

| 分数 | 新 Chameleon AUROC |
|---|---:|
| \(S_{\mathrm{tail}}\) | 0.6671 |
| \(S_{\mathrm{condlocal}}\) | 0.6872 |
| \(S_{\mathrm{P3}}\) | **0.6928** |

P3 相对谱尾提高 0.0257，配对 bootstrap 95% CI 为
[0.0033, 0.0494]；该增益在确认集上为正。P3 相对条件局部分支仅提高
0.0057，CI 为 [-0.0049, 0.0162]，因此不能声称融合显著优于新的条件
分支本身。

## 科学解释与边界

当前证据支持：

\[
\boxed{
\text{生成图的可迁移频域信号更适合表述为}
\quad
H-\mathbb E_{\mathrm{real}}[H\mid L],
\quad
\text{而不是无条件高频能量或固定周期峰。}
}
\]

这与奈奎斯特动机相容：生成过程中的多次采样与带宽限制可能改变给定
低频结构时可实现的高频分布。但实验仍未直接干预 U-Net 上下采样器，
所以不能从检测成功反推特定网络层的因果作用。

P3 仍有两个明确边界：

- DDA Macro-AUROC 只有 0.5251。刻意做像素和频率对齐的 VAE 重建仍需
  D2b 一类专用专家，不能假称 P3 是统一检测器。
- 外部 Chameleon real FPR 为 9.38%，高于内部约 3%。固定阈值可部署，
  但尚没有来源无关的 5% FPR 保证。

因此当前最佳定位是：P3 作为完整生成图的开放域主算子，D2b 作为对齐
重建辅助专家；下一阶段应研究有真实校准约束的机制专家并集，而不是再
扩大单一频谱分类器。

## 后续证据更新：P4/P5

后续 P4/P5 实验要求下调对单次 P3 确认的外推强度。P3 在另一块同样
排除全部历史图像的 512 real + 512 fake 上取得0.6417，而非0.6928；
两块合并 AUROC 为 **0.6670**。两块固定阈值 real FPR 分别为9.38%和
9.77%，阈值迁移比排序性能稳定。

异方差 P4 虽在独立真实图上准确校准 \(\widehat s(L)\)，却使外部排序
下降；事后选择的四相位均值 P5 在旧 Chameleon 达到0.7121，但在第五块
独立确认仅0.6520且FPR为17.77%，正式判定 FAIL。完整更新见
`CISE_P4_P5_RESULTS.md`。

## 关键文件

- `cise_p2_protocol.json`
- `cyclo_pilot/spectral_dof.py`
- `outputs/cise_p2_dev/metrics.json`
- `cise_p3_protocol.json`
- `cyclo_pilot/conditional_spectral.py`
- `outputs/cise_p3_dev/metrics.json`
- `cise_p3_confirmation_protocol.json`
- `outputs/cise_p3_confirmation/metrics.json`
- `outputs/cise_p3_confirmation/paired_audit.json`
