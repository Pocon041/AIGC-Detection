# Deep Nyquist quick pilot（2026-07-31）

## 目的

快速验证一个真正含深度学习、但仍保持 real-only 拟合的 Nyquist 算子：

1. 使用冻结的 V4 real-only 条件预测器；
2. 提取 9 个 SWT 条件标准化残差场；
3. 仅用真实图原图、能量匹配模糊和 factor-2 down-up surrogate 训练；
4. fake 标签只在模型与 epoch 固定后用于快速 GenImage 评价。

训练集为五个真实来源各 24 张，共 120 张；验证集各 8 张，共 40 张。训练使用 bicubic/Lanczos，验证的 surrogate 使用未见的 BOX→bicubic。测试只使用已经开放的 GenImage manifest，未读取 Chameleon、B4 或 DDA。

## 模型演化

普通跨尺度 CNN 容易学习锐度捷径：弱约束 hybrid 版本的 blur-vs-original AUROC 为 0.9525。将 blur invariance 提升为主约束后，该值降至 0.5131，但 GenImage Macro-AUROC 也从 0.6852 降至 0.6623，说明原先的部分收益确实来自模糊线索。

随后引入 `PolyphaseSetEncoder`：

- 将每个 level 的输入做 2×2 pixel-unshuffle；
- 四个采样相位共享同一个编码器；
- 用相位集合的均值、标准差和极差聚合，保证相位置换不变；
- 再显式融合三个 SWT level 及相邻 level 差分。

这比普通 CNN 更直接地表达 factor-2 Nyquist/polyphase 结构。

## 第一小块结果（每组 rank 0–31）

| 方法 | Macro-AUROC | Macro-AP | 最低生成器 AUROC | blur-vs-original AUROC |
|---|---:|---:|---:|---:|
| Cross-scale shape | 0.6631 | 0.6972 | 0.5557 | 0.9319（事后审计） |
| Cross-scale hybrid，弱 blur 约束 | 0.6852 | 0.7172 | 0.5049 | 0.9525（事后审计） |
| Cross-scale hybrid，强 blur invariance | 0.6623 | 0.7007 | 0.5850 | 0.5131 |
| Polyphase-set shape，强 blur invariance | 0.6632 | 0.7158 | 0.5859 | 0.5606 |
| **Polyphase-set hybrid，强 blur invariance** | **0.7210** | **0.7726** | **0.6250** | **0.5650** |
| Polyphase-set hybrid，扩大到 240 张 real train | 0.6950 | 0.7326 | 0.5996 | 0.5536 |

第一小块上，120 张训练的 polyphase hybrid 六类 AUROC 为：

```text
ADM         0.6738
Glide       0.8594
Midjourney  0.6250
SDv5        0.7373
VQDM        0.6777
Wukong      0.7529
```

它与 `low_D1` 的 Spearman 相关为 0.4144。使用各自的 real-only center/scale 做固定标准化后，1:1 融合在第一小块达到 Macro-AUROC 0.7809、Macro-AP 0.8266、最低生成器 AUROC 0.6475。

## 无改动复测（每组 rank 32–63）

同一训练缓存、同一随机种子、同一模型历史和同一 checkpoint 选择规则被原样复跑，仅将测试图换成同一已开放 manifest 的下一段 32 张/组。

| 方法 | Block 1 Macro-AUROC | Block 2 Macro-AUROC | 合并 64/组 Macro-AUROC | 合并最低 AUROC |
|---|---:|---:|---:|---:|
| Polyphase deep | 0.7210 | **0.5036** | 0.6139 | 0.4802 |
| `low_D1` | 0.7345 | 0.7936 | **0.7638** | **0.6335** |
| 1:1 fusion | 0.7809 | 0.6883 | 0.7371 | 0.6118 |

Polyphase deep 在第二块的各类 AUROC：

```text
ADM         0.2822
Glide       0.7285
Midjourney  0.3516
SDv5        0.6855
VQDM        0.3779
Wukong      0.5957
```

## 失败定位

第二块 real 的深度分数中位数相对第一块只上移约 0.42 个 real-validation MAD，因此结果崩溃不只是固定阈值或 real baseline 漂移。ADM、Midjourney 和 VQDM 的 fake 中位响应从第一块的正方向变成第二块的负方向，说明模型学到的是内容/生成器相关的重采样响应，而不是稳定的统一生成机制方向。

扩大 real 训练数据没有改善结果，进一步说明主要瓶颈是 surrogate-to-generator 机制错配，而不是简单的数据量、网络容量或 epoch 不足。

## 当前决策

```text
STOP：当前 input-domain down-up surrogate + blur-invariant polyphase classifier
不进入 Chameleon，不读取 B4，不扩到全量，不继续调网络容量。
```

保留的正面结论只有两项：

1. phase-permutation-invariant polyphase 网络比普通跨尺度 CNN 更有效；
2. 它在部分图像上与 `low_D1` 正交，但方向稳定性不足，当前不能用于融合。

下一条新假设必须直接解决“方向不稳定”：例如对真实残差的 polyphase embedding 做 one-class density/energy 建模，或同时使用多种物理上不同且方向对称的 surrogate，而不是继续把单一 down-up 二分类器做大。
