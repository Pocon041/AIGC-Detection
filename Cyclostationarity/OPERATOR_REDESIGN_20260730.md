# 算子与模型结构重设计：最终证据链

## 最终结论

当前最合理的系统不是把所有机制压成一个异常分数，而是保留三个职责
不同的通道：

```mermaid
flowchart LR
    X[输入图像] --> C[统一 JPEG Q75 视图]
    C --> R1[R1 多来源视觉专家]
    C --> D[D2b 重建残差专家]
    C --> P[P3 条件频谱解释器]
    R1 --> V[完整生成证据 p_visual]
    D --> E[重建型伪造证据 p_reconstruction]
    P --> A[频谱机制审计]
    V --> O[向量告警与固定阈值]
    E --> O
```

R1 是当前完整生成主检测器；D2b 只负责与真实图内容对齐的 VAE
重建型伪造；P3 保留为可解释条件频谱证据。D2b 在 Web 图上接近随机，
将其强制并入 R1 的单一排序分数会稳定降低 Web AUROC，因此当前不批准
单标量融合。

## 为什么此前结果不够

P3 的条件均值预测门槛确实成立，但其最终有符号投影使用了 GenImage
假图方向。真实流形双侧距离 P6 在 held-out real 上 FPR 只有 2.5%，
却仅得到 GenImage 0.614、DDA 0.494、Chameleon 0.478。这证明假图不
一定离真实残差流形更远；有效信息是有方向的条件关系偏移。

P7 将逐 patch MLP 换成同分辨率空间卷积。它没有上采样层，也排除了
边界 patch，但条件均值验证改进由 P3 的 74.6% 降到 64.8%，旧
Chameleon 从 0.692 降到 0.653。单独排除 P3 的外圈 patch 反而把
Chameleon 提到 0.703，说明边界排除有益，下降来自空间卷积在仅 384
张真实训练图上的空间共现过拟合。

线性真假头越充分优化，GenImage 可从约 0.776 提高到 0.789，但
Chameleon 同时从约 0.664 降到 0.586。GenImage 与 Chameleon 的 45
维偏移方向余弦为 0.77，而 DDA 与二者近乎正交。这支持“完整生成与
重建伪造需要不同专家”，不支持继续增强同一个二分类头。

## 编码混淆纠错

本地旧 ResNet checkpoint 在原生输入上达到 GenImage 0.879，并在三个
互斥 Chameleon block 上稳定约 0.795。然而统一成 JPEG Q75 后，两个
Web block 分别从 0.795/0.798 降到 0.581/0.565。由此确认原生 Web
结果主要含有编码或处理历史捷径，不能作为生成机制泛化证据。

R0 在约 3,400 张平衡 GenImage 子集上进行三轮快速微调。每张图同时
使用固定 Q75 视图和随机 JPEG/重采样视图，分类损失外加入两视图预测
的一致性损失，且冻结浅层和 BatchNorm。结果为：

- GenImage Q75：0.8809；
- 两个 Web block：0.6390、0.6104；
- DDA：0.5231。

R1 再加入一个旧 Web block 的 384 real + 384 fake，使用
Gen-real、Gen-fake、Web-real、Web-fake 四组等概率采样，固定训练两
个 epoch。它在不牺牲 GenImage 的前提下显著改善 Web：

| 算子 | GenImage | 旧 Web | Web block A | Web block B | DDA |
|---|---:|---:|---:|---:|---:|
| R0 Q75 | 0.8809 | 0.6070 | 0.6390 | 0.6104 | 0.5231 |
| R1 Q75 | **0.8787** | **0.7481** | **0.7544** | **0.7147** | 0.5301 |

R1 随后在排除 8,850 个历史路径及内容哈希的全新 512+512 block 上取得：

- AUROC **0.7390**；
- 95% bootstrap CI **[0.7078, 0.7688]**；
- 固定阈值真实 FPR **5.47%**；
- 固定阈值假图 TPR **21.09%**；
- balanced accuracy **0.5781**。

预冻结规则要求 balanced accuracy 严格大于 0.58，因此正式 verdict
仍为 **FAIL**，不能因只差 0.0019 而改门槛。科学解释应区分两件事：
排序泛化已经成立；5% FPR 工作点的灵敏度尚未通过预设门槛。

## GenImage 与重建型结果

用户要求保留 GenImage 主报告。当前 codec-controlled 主结果为 R1 的
**0.8787 AUROC**。它没有使用 GenImage validation 做早停或挑选 epoch。

D2b 在新的 DDA 配对内容上为 **0.6070 Macro-AUROC**，95% CI
[0.5823, 0.6319]，但 GenImage 只有 0.7045，旧 Chameleon 只有
0.5067。它是有价值但窄域的重建专家。

简单 Bonferroni OR 和等权 Fisher 融合虽能提高多环境最差 AUROC，却
会让无关 D2b 噪声污染 Web 排序。冻结的 0.60 R0 + 0.40 D2b 在全新
block 上只有 0.6079，且 fixed-threshold balanced accuracy 0.5107，
正式 FAIL。该负结果直接支持向量输出。

## 当前推荐的检测接口

对每张图返回：

$$
\left(
p_{\mathrm{visual}},
p_{\mathrm{reconstruction}},
s_{\mathrm{P3\ audit}}
\right).
$$

其中 R1 与 D2b 分别使用注册真实来源的固定经验阈值。若产品必须输出
单个二值告警，可对两个预先固定的分支阈值做 Bonferroni 控制后的 OR；
但论文排序指标应分别报告两类机制，不应再用一个融合 AUROC 掩盖边界。

开放世界阈值保持固定，但固定发生在部署协议层：离线注册的正常参考库
至少覆盖 ImageNet、LSUN、COCO 与 Web-like real。遇到未注册来源时，
固定阈值没有 conformal 覆盖保证，必须把来源漂移作为审计量报告。

## 下一步优先级

1. 在新的非 Chameleon 外部来源验证 R1，而不是继续切同一数据池；
2. 对 R1 做生成器留一和真实来源留一，报告最坏域而非只报宏平均；
3. 扩充 codec augmentation 到 WebP、社交平台 resize 和截图链；
4. 把 P3 残差图作为解释监督或辅助一致性目标，但不直接并入主分数；
5. 为 D2b 寻找第二个独立重建型数据集，验证其 0.607 是否可复现。

CIFAKE 的 32×32 输入不满足冻结 256×256 算子域，已在读取分数前记录
为 NOT_APPLICABLE；不能通过事后上采样把它伪装成冻结协议结果。
