# Real-only Nyquist 算子扩展实验

_Cyclostationarity 项目 · 机制算子研究记录 · 2026-07-30_

---

## 📋 摘要

本轮围绕一个更严格的问题展开：不使用任何 AIGC 标签，能否把真实图经历显式采样损失后的变化，转化为可迁移的生成图检测方向。四个实验给出了清晰的正负对照。真实高低频配对关系可以被准确学习，但配对兼容度本身不能检测生成图；对输入再施加一次采样干预后，真假图的响应也近乎相同。真正有效的是：在真实图上构造 2× 与 4× 下采样—上采样代理退化，并将其在条件频谱残差空间中的稳定变化方向作为检测方向。

新的 `S_nyquist_surrogate` 完全不使用 fake 选择坐标、符号或阈值，在 GenImage-Tiny 上达到 **0.7527 Macro-AUROC**，在两个 Chameleon 块合并后达到 **0.6649 AUROC**。它相对旧 real-only 频率几何在 Chameleon 上取得稳定增益，但仍低于使用 GenImage fake 选择方向的 P3。视觉局部异常与 Nyquist 分支互补，但固定标量融合不能同时保持两个专家的最佳排序，因此推荐保留二维输出。

**关键词：** Nyquist 代理退化，条件频谱创新，real-only，开放世界检测，GenImage，Chameleon

## 🎯 研究问题

本轮回答三个问题：

1. 真实图中的低频—高频条件依赖是否可以学习，且是否会在生成图中系统性减弱？
2. 显式采样损失能否提供不依赖 fake 标签的有符号检测方向？
3. 真假图对同一个采样干预的响应是否不同，从而形成更直接的机制算子？

严格边界如下：

- 当前拟合、坐标选择与阈值校准不读取 GenImage fake 或 Chameleon 图像
- Chameleon real 不进入任何阈值调整
- 所有输入统一为 256×256、JPEG Q75、4:2:0 视图
- DDA-COCO 不在本轮评估范围
- ImageNet 预训练视觉骨干属于 AIGC-label-free，而不是通用 label-free

## 🔬 方法

### 实验数据与门槛

扩展真实参考库包含 ImageNet、COCO-train 与 LSUN 三个来源，共 3,072 张互异真实图：1,920 张用于参考拟合，768 张用于阈值校准，384 张用于独立真实图门槛。GenImage 固定评估块包含 128 张 real 与六个生成器各 128 张 fake；两个 Chameleon 块各包含 512 张 real 与 512 张 fake。

每个实验必须先通过冻结的真实图门槛，之后才能读取测试文件：

\[
\operatorname{FPR}_{\mathrm{heldout}}\le 0.05,
\qquad
\max_s\operatorname{FPR}_{\mathrm{heldout},s}\le 0.10.
\]

### 四条算子路径

```mermaid
flowchart LR
    accTitle: Real-only Nyquist Operator Audit
    accDescr: Four AIGC-label-free operator paths start from codec-controlled real images; only the surrogate-direction path transfers, while compatibility and intervention-response paths fail and the visual expert remains complementary

    real_input([📥 多来源真实图]) --> codec_view[⚙️ 统一 Q75 视图]
    codec_view --> conditional_repr[🧠 条件频谱表示]
    conditional_repr --> compatibility[🔍 配对兼容度]
    conditional_repr --> surrogate[🧪 采样损失方向]
    conditional_repr --> response[🔄 二次退化响应]
    codec_view --> visual_local[🧠 视觉局部异常]
    compatibility --> compatibility_fail([❌ 不可检测])
    surrogate --> surrogate_pass([✅ 跨域有效])
    response --> response_fail([❌ 响应相同])
    visual_local --> vector_output([📤 双专家输出])
    surrogate_pass --> vector_output

    classDef process fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef success fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef danger fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef output fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#3b0764

    class codec_view,conditional_repr,compatibility,surrogate,response,visual_local process
    class surrogate_pass success
    class compatibility_fail,response_fail danger
    class real_input,vector_output output
```

### 条件配对兼容度

CMI 分支只用真实图训练二塔网络区分正确配对 \((L_p,H_p)\) 与同图内部打乱后的 \((L_p,H_{\pi(p)})\)。负样本保持图像级频率边际分布不变，模型只能学习局部条件依赖。图像检测分数为真实配对平均 logit 与多次错配平均 logit 的间隔异常。

### Nyquist 代理退化方向

对每张参考真实图构造 factor-2 与 factor-4 Lanczos 下采样—上采样视图，并在同一次最终 JPEG Q75 后提取冻结 P3 的 45 维条件频谱残差特征。对来源 \(s\)、倍率 \(a\) 与坐标 \(j\)，定义配对效应：

\[
e_{s,a,j}
=
\operatorname{Median}_{x\in s}
\left[
\frac{F_j(DU_a(x))-F_j(x)}{d_j^{\mathrm{real}}}
\right].
\]

坐标只有在三个真实来源与两个倍率上符号完全一致、最小效应至少为 0.1，且真实来源中位数偏移不超过 1 MAD 时才能进入投影。权重冻结为：

\[
w_j
=
\frac{
\operatorname{sign}(e_j)
\min\!\left(\min_{s,a}|e_{s,a,j}|,1\right)
}{
\sum_k
\min\!\left(\min_{s,a}|e_{s,a,k}|,1\right)
}.
\]

最终使用真实参考中位数与 MAD 标准化投影，不读取 fake 决定方向。

### 主动 Nyquist 响应

主动响应分支在推理时再次施加 factor-2 干预，计算：

\[
\Delta F(x)=F(DU_2(x))-F(x).
\]

真实响应先投影到固定 12 维 PCA 子空间，再分别拟合三个来源的 Ledoit-Wolf 高斯几何；图像分数为到任一真实来源响应流形的最小 Mahalanobis 距离。

## 📊 结果

### 总体结果

| **算子** | 真实 heldout FPR | GenImage Macro | 最低生成器 | Chameleon 合并 | 判定 |
| --- | ---: | ---: | ---: | ---: | --- |
| 条件配对兼容度 | 0.0312 | 0.4544 | 0.3466 | 0.5009 | No-Go |
| 旧频率几何 | 0.0417 | 0.7374 | 0.5511 | 0.6351 | 参考基线 |
| Nyquist 代理方向 | 0.0339 | **0.7527** | **0.5812** | 0.6649 | 保留 |
| 主动 Nyquist 响应 | 0.0443 | 0.5167 | 0.4578 | 0.4983 | No-Go |
| 视觉局部异常 | 0.0286 | 0.5431 | 0.2547 | **0.7593** | 保留 |
| 固定 Nyquist—视觉融合 | 0.0339 | 0.7378 | 0.4557 | 0.7038 | 折中 |
| P3 fake 定向投影 | 0.0281 | **0.7839** | **0.6664** | 0.6670 | 非纯 real-only |

### Nyquist 代理方向的生成器分解

| **生成器** | AUROC |
| --- | ---: |
| ADM | 0.7802 |
| GLIDE | 0.9601 |
| Midjourney | 0.7951 |
| SD-v1.5 | 0.7155 |
| VQDM | 0.5812 |
| Wukong | 0.6844 |
| Macro | **0.7527** |

该投影从 45 个坐标中冻结选择 24 个。factor-2 与 factor-4 真实代理退化配对 AUROC 分别为 0.9755 与 0.9975，说明该方向确实准确描述了显式采样损失。

### 固定阈值工作点

| **算子** | Gen real FPR | Gen fake TPR | Chameleon real FPR | Chameleon fake TPR |
| --- | ---: | ---: | ---: | ---: |
| Nyquist 代理方向 | 0.0391 | 0.2813 | 0.1143 | 0.2744 |
| 视觉局部异常 | 0.0312 | 0.0781 | 0.0312 | 0.0518 |
| 固定融合 | 0.0391 | 0.2070 | 0.0605 | 0.1719 |

Nyquist 分支在 Chameleon 上具有中等排序能力，但内部真实阈值迁移后 external real FPR 升至 11.43%。视觉分支的 Chameleon 排序最好且 real FPR 稳定，但在固定高阈值处灵敏度较低。标量融合降低两类分支的极端问题，却没有在 AUROC 上支配任一专家。

### 配对 bootstrap 审计

使用固定路径上的分层配对 bootstrap 进行 500 次探索性重采样：

| **比较** | AUROC 差 | 95% 区间 | 解释 |
| --- | ---: | ---: | --- |
| Nyquist − 旧频率，GenImage | +0.0154 | [-0.0161, 0.0506] | 未排除抽样波动 |
| Nyquist − 旧频率，Chameleon | +0.0298 | [0.0130, 0.0481] | 稳定正增益 |
| Nyquist − P3，GenImage | -0.0312 | [-0.0650, -0.0014] | fake 定向仍更强 |
| Nyquist − P3，Chameleon | -0.0021 | [-0.0135, 0.0089] | 两者基本相当 |

## 💡 科学解释

### 已被支持的结论

真实图确实存在可学习的低频—高频条件关系；CMI 验证 pair-AUROC 为 0.9221。但生成图并没有一致地破坏这种关系，因此“条件依赖强度”不是检测量。相反，显式采样损失在真实条件频谱残差空间中形成稳定方向，而多类生成图部分落在该方向上。这支持把 Nyquist 理论转化为真实图自监督代理任务，而不是直接寻找固定棋盘格峰值。

### 已被否定的结论

真假图对二次 factor-2 干预的响应几乎不可区分。主动响应子空间可解释 91.37% 的真实响应方差，但测试 AUROC 接近 0.5。这说明有效信息主要存在于原始图像在条件频谱空间中的位置，而不是对统一后处理的局部导数。继续增加响应模型容量缺少实验依据。

### 仍不能声称的内容

Nyquist 代理方向并不证明所有生成器都等价于 Lanczos 下采样—上采样，也不能识别某个 U-Net 层的因果贡献。生成模型可以通过跳连、非线性卷积、噪声注入和后处理重新合成高频；当前结果只表明显式采样损失是一个有用的真实图自监督代理方向。

## 🎯 当前决策

严格 AIGC-label-free 路线应保留两个并列专家：

\[
\boxed{
\left(
S_{\mathrm{nyquist\ surrogate}},
S_{\mathrm{visual\ local}}
\right)
}
\]

其中 Nyquist 分支负责 GenImage 型条件频谱偏移，视觉局部分支负责 Chameleon 型局部语义纹理异常。若接口被迫输出单标量，可使用冻结的 `S_nv_union`，但必须同时报告其 GenImage 最低生成器仅 0.4557，不能把折中结果描述为统一改进。

下一阶段优先级如下：

1. 冻结 Nyquist surrogate v1，不再修改 24 个坐标或当前结果
2. 预注册滤波器稳定性 v2，仅保留 Lanczos、bicubic 与 area 代理退化共同支持的方向
3. 增加 Web-like 外部真实参考来源，优先解决 Nyquist 分支 11.43% 的 Chameleon real FPR
4. 在全新生成器集合上做一次真正未见来源确认，不再把当前 Chameleon 块用于模型选择
5. 保留二维专家输出；只有在真实图与合成代理任务上预先验证路由规则后，才重新考虑标量融合

## 2026-07-31 失败复盘：校准稳定不等于机制对齐

### 残差域解析干预锥

在既有 P0 特征缓存上构造了 24 维尺度斜率/曲率与相邻尺度相关特征，并只用解析残差干预拟合 NNLS 机制锥。该分支的真实门槛表现很好：overall、最坏来源与最大 LOSO FPR 分别为 0.0219、0.0313 与 0.0469；但 GenImage Macro/最低生成器 AUROC 只有 0.5401/0.4641，历史 Chameleon 也只有 0.5417。与 `S_tail` 的固定 max-union 把 GenImage 从 0.7542 降到 0.7263，在历史 Chameleon 上仅从 0.6366 增到 0.6411。

因此该路线被否决。原因不是阈值或真实源校准失败，而是残差域干预把预期方向代数地写进了特征，不能证明该方向与真实生成机制一致。后续机制 ray 必须来自检测器之外的输入图像域完美重建干预，并重新运行完整 SWT/V4。

### 双侧 real-null copula

针对视觉 one-class 在不同生成器上出现相反单向 AUC 的现象，又用互不重叠的 real branch-fit/calibration/heldout 分割拟合了经验边缘 CDF 与 Ledoit-Wolf Gaussian copula。通过真实门槛的两个分支为：

| 分支 | heldout overall/max-source FPR | 最大 post-score LOSO | GenImage Macro/Min | 历史 Chameleon |
| --- | ---: | ---: | ---: | ---: |
| 双侧视觉局部 1D | 0.0208/0.0312 | 0.0625 | 0.5403/0.4537 | 0.4188 |
| 双侧频率 copula 2D | 0.0365/0.0547 | 0.0781 | 0.6713/0.5500 | 0.5145 |

双侧化没有把“低于真实距离”变成有效异常证据，说明低分生成图多数仍落在宽阔的真实支持内部，而不是位于真实分布另一侧的极端尾部。该方向同样停止，不再通过更换 copula 或追加维度调参。

当前 Major Revision 聚焦三个实质变化：输入域可实现干预、显式投影掉来源与 benign post-processing nuisance、以及 valid-support 的局部跨尺度条件创新；不会继续扩张旧解析锥或双侧融合。

## 🔗 关键文件

- [CMI 协议](realonly_cmi_contrastive_protocol.json)
- [CMI 结果](outputs/realonly_cmi_contrastive/report.md)
- [Nyquist surrogate 协议](realonly_nyquist_surrogate_protocol.json)
- [Nyquist surrogate 结果](outputs/realonly_nyquist_surrogate/report.md)
- [Nyquist—视觉融合协议](realonly_nyquist_visual_union_protocol.json)
- [Nyquist—视觉融合结果](outputs/realonly_nyquist_visual_union/report.md)
- [主动响应协议](realonly_nyquist_response_protocol.json)
- [主动响应结果](outputs/realonly_nyquist_response/report.md)

---

_最后更新：2026-07-31_
