# CRPT D1–D2b 扩展实验审计

## 总体结论

这轮实验得到两条不同、不能混为一谈的结论：

1. **E0 的无监督双侧 CRPT 仍是当前最可靠的开放域主算子。** 它在全新
   Chameleon 1024 real + 1024 fake 上取得 0.6593 AUROC，并且固定
   阈值仍有 0.5850 balanced accuracy。
2. **保留九个子带细节并用对齐 VAE 重建监督，能够检测 DDA-COCO 的
   微弱重建信号，但会变成领域专用方向。** D2b 在全新 DDA 内容上达到
   0.6070 Macro-AUROC，却在新的 Chameleon 512+512 上退化到 0.5067。

因此当前不能宣称已经得到统一的开放世界检测器。最准确的定位是：

\[
\boxed{
\text{E0：开放域无监督异常分数}
\quad+\quad
\text{D2b：对齐重建专用辅助分支}
}
\]

## D1：增加 COCO real 的多来源枢轴

D1 不改变 E0 的五个特征、权重或预测器，只把 COCO-train real 加入
reference、threshold calibration 和 held-out real gate。

固定阈值从 6.58194 上升到 8.35714。三来源 held-out real FPR 为：

| 来源 | D1 FPR |
|---|---:|
| ImageNet | 7.03% |
| LSUN | 0.00% |
| COCO-train | 1.56% |
| 总体 | 3.44% |

real-only gate 通过，但和 E0 在相同图像上的总体误报数没有实际减少。
D1 在未见 COCO-val 上的 FPR 为 3.125%，说明阈值稳定；然而六类
DDA-COCO 的检测结果为：

| 分数 | DDA Macro-AUROC |
|---|---:|
| D1 CRPT | 0.4923 |
| E0 CRPT | 0.4817 |
| \(T_{GM}\) | 0.5083 |
| \(T_{GMN}\) | 0.4803 |

D1 的95% CI为[0.4822, 0.5022]，固定阈值 balanced accuracy 为
0.5020，因此 D1 在 DDA 上为明确 NO-GO。

DDA-COCO 本身就是针对像素和频率双重对齐构造的困难 VAE 重建测试集；
官方论文也显示大量通用检测器在该数据上接近随机，这与本实验一致。
[官方论文](https://papers.nips.cc/paper_files/paper/2025/file/991c9f1799cfeebb4217baaacc462d86-Paper-Conference.pdf)，
[官方实现](https://github.com/roy-ch/Dual-Data-Alignment)。

## GenImage 强制报告

### D1 无监督 CRPT

| 生成器 | D1 AUROC |
|---|---:|
| VQDM | 0.5730 |
| SD-v1.5 | 0.6023 |
| Wukong | 0.6261 |
| ADM | 0.5287 |
| GLIDE | 0.9463 |
| Midjourney | 0.8046 |
| **Macro** | **0.6802** |
| **Minimum** | **0.5287** |

相比 E0，Macro 从0.6630提高到0.6802，最低类从0.4976提高到0.5287；
但 \(T_{GM}\) 的 Macro 为0.7583，因此 D1 不是 GenImage 最强算子。

## D2：保留九子带结构

D1 把每张图压成五个标量。配对分析发现 DDA real/fake 分数相关达到
0.96–0.999，图像内容方差淹没了微弱重建差异。因此 D2 固定保留：

- 每个子带的 residual mean；
- log residual energy；
- skewness；
- excess kurtosis；
- spatial whiteness；
- low-frequency dependence；
- \(9\times9\) trace-normalized covariance 的45个上三角项。

总维数为99。模型只使用固定 \(C=1\)、class-balanced L2 logistic，
没有特征选择或超参数搜索；交叉验证按 COCO 文件名分组。

在最初256个配对身份上，D2 grouped OOF Macro-AUROC 为0.5980，
95% CI [0.5727, 0.6229]。虽然5/6类超过0.55且CI门槛通过，但预注册的
point estimate \(>0.60\) 失败，因此原 D2 必须记为 FAIL。

失败候选仍按要求报告 GenImage：

| 生成器 | D2 AUROC |
|---|---:|
| VQDM | 0.8018 |
| SD-v1.5 | 0.6981 |
| Wukong | 0.6597 |
| ADM | 0.7596 |
| GLIDE | 0.8027 |
| Midjourney | 0.7347 |
| **Macro** | **0.7428** |
| **Minimum** | **0.6597** |

它的 Macro 略低于 \(T_{GM}\) 的0.7583，但最低生成器明显高于
\(T_{GM}\) 的0.6118，说明对齐重建监督减少了生成器偏科。

## D2b：只增加训练内容

D2b 没有修改99维表示、分类器或超参数，只新增256个配对训练身份，
并在另256个完全未见身份上确认。训练总量为512对。

| DDA generator | Confirmation AUROC |
|---|---:|
| FLUX.1 | 0.5267 |
| SD-VAE EMA | 0.5745 |
| SD-VAE MSE | 0.6285 |
| SDXL-VAE | 0.6060 |
| SD 2.1 | 0.6277 |
| SD 3.5 Large | 0.6787 |
| **Macro** | **0.6070** |

Macro 的配对 bootstrap 95% CI 为[0.5823, 0.6319]，5/6类超过0.55，
所有 D2b 门槛通过。由此可以确认：增加对齐重建训练内容能够稳定
细粒度残差方向。

但是 D2b 的 GenImage Macro 降至0.7045：

| 生成器 | D2b AUROC |
|---|---:|
| VQDM | 0.7849 |
| SD-v1.5 | 0.6733 |
| Wukong | 0.6495 |
| ADM | 0.7473 |
| GLIDE | 0.7055 |
| Midjourney | 0.6664 |
| **Macro** | **0.7045** |
| **Minimum** | **0.6495** |

在第三块、排除此前3328张图的新 Chameleon 512+512 上，冻结 D2b
AUROC 只有0.5067，95% CI [0.4699, 0.5416]。这证明它学到的是
VAE重建方向，而不是统一的开放域生成信号。

## 探索性融合

D2 与 \(T_{GM}\) 的等权目标域 real-ECDF 融合在 GenImage 上达到
0.7959 Macro-AUROC，最低类0.7310；但 DDA grouped OOF 仅0.5677，
低于单独 D2 的0.5980。该分析使用目标域 real ECDF、没有固定阈值，
并且发生在看到结果以后，因此只能说明互补性，不能作为冻结主结果。

## 证据等级与下一步

当前证据支持：

- 全局双侧残差几何可以提供中等强度的 Chameleon 开放域信号；
- 子带级能量、峰度与协方差保留了全局五维统计遗漏的 VAE 重建信号；
- 对齐重建监督提高 DDA，却会降低 GenImage 并在 Chameleon 失效。

当前证据不支持：

- 一个固定方向同时覆盖完整生成、VAE重建和互联网未知来源；
- 从检测结果反推 U-Net/Nyquist 因果机制；
- 将 D2b 用作固定阈值开放世界检测器。

下一阶段若继续，应该把问题明确改写为多环境稳健学习：

\[
\min_\theta\max_{e\in\{
\text{DDA},\text{GenImage generators}
\}}
\mathcal L_e(\theta),
\]

同时在独立 real-only 数据上约束 FPR。不能继续用单一数据集 Macro-AUROC
选择方向，也不能再把 Chameleon 当调参集。E0 和 D2b 应作为两个固定
分支进入该实验，而不是先手工加权。

## 关键输出

- `outputs/crpt_d1_real_gate/`
- `outputs/crpt_d1_dda/`
- `outputs/crpt_d2_detailed_dev/`
- `outputs/crpt_d2_detailed_genimage/`
- `outputs/crpt_d2b/`
- `outputs/crpt_d2b_genimage/`
- `outputs/crpt_d2b_chameleon/`
- `outputs/crpt_d2_fusion_exploratory/`
