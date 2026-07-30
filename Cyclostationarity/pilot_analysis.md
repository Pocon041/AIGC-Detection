# Cyclostationarity pilot：首轮实现与结论

日期：2026-07-28  
环境：`EIT`

## 1. 当前完成的范围

本轮只实现了解析机制 pilot，没有训练 MAE 或真假分类器。

已实现：

- 原分辨率读取，主条件不执行 resize；
- 64×64 Hann 窗口、16 像素整数步长、每图最多 16 个窗口；
- 周期 2、4、8、16 的二维 magnitude-squared cyclic coherence；
- 两组无架构意义的 control cyclic frequencies；
- RGB 跨通道相对循环相位及圆集中度；
- 尺度 2、4、8 的多相傅里叶非零模态；
- PSD 和邻域相关性对照；
- real discovery / calibration / test 图像级拆分；
- discovery-only robust normalization；
- 对整个候选频率最大统计量进行 conformal 校准；
- JPEG95、bicubic resize、phase scrambling 敏感性控制；
- Level-1 解析多速率 sanity check。

## 2. 数据协议

GenImage-Tiny 中不同生成器目录的自然图来自重复的 ImageNet 来源，因此
只从 `imagenet_ai_0419_biggan` 抽取一份 canonical real pool。

Native quick pilot：

- discovery real：48；
- calibration real：48；
- test real：48；
- test fake：7 个生成器 × 24 = 168；
- transformed controls：96；
- 总特征行数：408；
- 失败样本：0；
- 运行时间：133.2 秒。

数据审计发现：

| Label | Original format |
|---|---|
| Real | 全部 JPEG |
| Fake | 全部 PNG |

因此 native 结果不能用于 codec-independent 的因果结论。

## 3. GenImage-Tiny 主结果

### 3.1 Native condition

| Feature bank | AUROC | 95% bootstrap CI |
|---|---:|---:|
| Architecture-motivated cyclic coherence | 0.583 | [0.494, 0.677] |
| Control cyclic frequencies | 0.468 | [0.385, 0.551] |
| Polyphase modes | 0.773 | [0.689, 0.848] |
| PSD | 0.756 | [0.680, 0.825] |
| Neighbor statistics | 0.637 | [0.552, 0.721] |
| Cycle + phase + polyphase joint | 0.756 | [0.674, 0.824] |

配对 bootstrap AUROC 差异：

| Comparison | Difference | 95% CI |
|---|---:|---:|
| Architecture cyclic − control cyclic | +0.116 | [0.072, 0.164] |
| Architecture cyclic − PSD | −0.173 | [−0.277, −0.064] |
| Cycle joint − PSD | −0.000 | [−0.065, 0.057] |

解释：

1. 候选周期不是完全随机的频率响应，因为它稳定优于 control bank；
2. 纯循环检测仍然很弱，其置信区间包含 0.5；
3. 多相模态的较高 AUROC 没有超越 PSD；
4. 当前 joint signature 没有显示出相对 PSD 的独立增量价值。

### 3.2 Unified JPEG95 sensitivity

所有 discovery、calibration 和 test 图像重新编码为 JPEG95，并在该条件
下重新拟合 real reference。使用 32/32/32 张 real 和每生成器 16 张
fake，共 208 张，运行 88.8 秒。

| Feature bank | AUROC | 95% bootstrap CI |
|---|---:|---:|
| Architecture-motivated cyclic coherence | 0.668 | [0.559, 0.771] |
| Control cyclic frequencies | 0.541 | [0.440, 0.645] |
| Polyphase modes | 0.784 | [0.682, 0.872] |
| PSD | 0.732 | [0.638, 0.820] |
| Cycle joint | 0.768 | [0.673, 0.856] |

在该敏感性条件下：

| Comparison | Difference | 95% CI |
|---|---:|---:|
| Architecture cyclic − control cyclic | +0.127 | [0.070, 0.194] |
| Architecture cyclic − PSD | −0.064 | [−0.194, 0.056] |
| Cycle joint − PSD | +0.036 | [−0.021, 0.099] |

统一最终编码后，候选循环频率仍优于 control bank，但 cycle joint 相对
PSD 的增益仍不显著。真实图原先已经具有 JPEG 历史，因此这只是敏感性
分析，不是严格 codec control。

### 3.3 跨生成器差异

统一 JPEG95 条件下，纯循环相干性的分生成器 AUROC：

| Generator | AUROC |
|---|---:|
| BigGAN | 0.883 |
| Midjourney | 0.793 |
| GLIDE | 0.717 |
| Wukong | 0.680 |
| SD v1.5 | 0.561 |
| ADM | 0.543 |
| VQDM | 0.500 |

该差异说明当前信号可能对某些合成晶格明显，但还不是跨 decoder 家族的
通用签名。不能用 BigGAN 或 Midjourney 的效果代表扩散模型整体。

## 4. Level-1 多速率 sanity check

对同一批 32 个平稳随机纹理执行四倍上采样：

| Operation | Period-4 coherence median | High-band PSD median |
|---|---:|---:|
| Nearest | 0.9995 | 0.3724 |
| Nearest + phase scrambling | 0.1783 | 0.3725 |
| Bilinear | 0.3175 | 0.0718 |
| Kaiser bandlimited | 0.0332 | 0.0003 |

该实验支持两项有限结论：

1. 多速率插值方式足以显著改变目标循环频率响应；
2. phase scrambling 在保持高频 PSD 比率几乎不变时，将目标循环相干性
   从 0.9995 降到 0.1783，说明估计器不等价于普通功率谱能量。

它只通过了机制可实现性检查，不能归因真实生成图。

## 5. 硬门槛状态

| Gate | Current status | Reason |
|---|---|---|
| A. Paired decoder mechanism | 未通过 | 只有解析系统，还没有标准/抗混叠 decoder 配对干预 |
| B. Specificity beyond resize/JPEG/CFA | 未通过 | Cycle joint 尚未显著超过 PSD，且数据有 JPEG/PNG 混杂 |
| C. Cross-family generalization | 未通过 | ADM、VQDM、SD v1.5 接近随机 |
| D. Incremental value over PSD/NPR | 未通过 | Joint − PSD 的置信区间包含 0 |
| E. Post-processing robustness | 部分支持 | JPEG95 下仍有弱信号，resize/crop 证据不足 |

因此当前决策是：

\[
\boxed{
\text{继续一个低成本 decoder 机制对照，但不进入 Polyphase MAE。}
}
\]

## 6. 下一步最小实验

下一步只做配对 decoder 干预：

1. 固定当前周期集合、窗口、聚合和归一化，不根据 test 重新选特征；
2. 使用同一批输入、latent、decoder 权重与输出分辨率；
3. 仅在 decoder upsampling 路径加入或移除抗混叠滤波；
4. 同时报告循环相干性、径向 PSD、高频能量、PSNR 和 LPIPS；
5. 检查循环相干性下降是否在 PSD/输出质量匹配后仍然存在。

如果该配对干预无效，应停止这条方法路线；如果有效，再寻找至少两个
未参与设计的 decoder 家族做外部验证。
