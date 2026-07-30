# SCPG-v4 在 Chameleon 上的冻结 zero-shot 测试

## 结论

冻结的 GenImage GMNQ 检测器没有在 Chameleon 上保持有效性能：

\[
\operatorname{AUROC}_{\mathrm{SCPG}}=0.5369,
\qquad
95\%\ \mathrm{CI}=[0.5020,0.5716].
\]

它仅勉强高于随机水平，未通过预注册的“有用信号”门槛。更简单的无符号
径向分数 \(T_{GM}\) 达到 0.5880，显著优于冻结 GMNQ：

\[
\Delta_{\mathrm{SCPG}-T_{GM}}=-0.0511,
\qquad
95\%\ \mathrm{CI}=[-0.0834,-0.0199].
\]

因此当前证据支持：

\[
\boxed{
\text{条件残差幅度存在弱迁移信号，但 GenImage 有符号方向不具备外部稳定性}
}
\]

## 一、协议与数据

Chameleon 目录包含 14,863 张 real 和 11,170 张 fake，只有二分类标签，
没有生成器或来源元数据。

协议在提取任何分数前冻结：

| Split | 数量 | 用途 |
|---|---:|---|
| external real calibration | 256 | 仅用于 real-only conformal companion |
| zero-shot real test | 512 | 主 AUROC |
| zero-shot fake test | 512 | 主 AUROC |

尺寸审计后共有 14,767 张 real 和 11,109 张 fake 满足
\(256\times256\) 无缩放中心裁剪条件。

选择样本与 4,416 张冻结 GenImage predictor/detector 图像进行逐文件
SHA-256 审计：

- 精确内容重叠：0；
- 所选样本内部重复：0；
- 跨标签重复：0。

模型、Q75 预处理、白化参考、GMNQ 系数、分数方向和 GenImage 阈值均未
修改。

## 二、zero-shot 主结果

| 分数 | AUROC | 95% CI | AP |
|---|---:|---:|---:|
| Frozen SCPG global | 0.5369 | [0.5020, 0.5716] | 0.5414 |
| \(T_{GM}\) | **0.5880** | [0.5534, 0.6223] | **0.5685** |
| \(T_{GMN}\) | 0.5695 | [0.5343, 0.6042] | 0.5501 |

预注册门槛：

| Gate | 结果 |
|---|---|
| SCPG AUROC 下界 \(>0.5\) | PASS |
| SCPG AUROC 下界 \(>0.65\) | **FAIL** |
| SCPG 相对 \(T_{GM}\) 的增益下界 \(>0\) | **FAIL** |
| 冻结阈值 balanced accuracy \(>0.55\) | **FAIL** |

冻结 GenImage 阈值产生：

- real FPR：0.5156；
- fake TPR：0.5820；
- balanced accuracy：0.5332。

这说明分数的绝对位置发生了严重真实域偏移，GenImage 阈值不能直接部署。

## 三、真实图重校准 companion

使用 256 张 Chameleon real calibration 计算 conformal p-value，在
\(\alpha=0.05\) 时：

- test real 经验 FPR：0.0449；
- test fake TPR：0.0820；
- balanced accuracy：0.5186。

真实校准可以恢复目标 FPR，但不能恢复检测能力。该结果也不能被解释为
对其他未来来源具有 conformal 覆盖保证。

## 四、失败机制

固定 GMNQ 系数的分量组审计：

| 冻结分量 | GenImage Macro-AUC | Chameleon AUROC |
|---|---:|---:|
| GM linear | 0.7696 | **0.4798** |
| NLL linear | 0.7219 | 0.5864 |
| GM squared | 0.6781 | 0.5094 |
| NLL squared | 0.5007 | 0.5082 |
| All GM | 0.8090 | 0.5106 |
| All NLL | 0.7262 | **0.5858** |
| Full GMNQ | 0.8279 | 0.5369 |

18 个冻结有符号线性特征中，8 个在 Chameleon 上的方向性 AUROC 低于
0.5。

最明显的反转来自 `j2_D`：

- 它在 GenImage 上是贡献最大的子带；
- 冻结 `gm_j2_D` 方向在 GenImage 上为 0.7249；
- 同一方向在 Chameleon 上降到 0.4540；
- 从冻结 GMNQ 中遮蔽 `j2_D`，Chameleon AUROC 反而从 0.5369
  提升到 0.5724。

此外，Chameleon real 相对 GenImage real 存在明显特征漂移：

- `gm_j1_H` 均值移动约 \(-0.79\) 个 GenImage real 标准差；
- `gm_j2_D` 均值移动约 \(-0.69\) 个标准差；
- 多个 GM 特征在 Chameleon real 上的方差扩大到 GenImage 的
  1.5–2.4 倍。

## 五、科学解释

本结果不否定低频条件预测本身。\(T_{GM}\) 和 \(T_{GMN}\) 均显著高于
0.5，说明条件失配的总体幅度仍携带弱外部信号。

被否定的是更强的假设：

\[
\boxed{
\text{GenImage 上学到的九子带有符号异常方向可直接迁移到任意外部来源}
}
\]

可能的混合原因包括：

1. Chameleon real 的图像来源、语义和处理链与 ImageNet real 不同；
2. Chameleon fake 可能由不同且未知的生成器混合组成；
3. 有符号 GM 特征对数据来源的自然纹理统计比径向幅度更敏感；
4. 当前 predictor 只在 ImageNet real 上学习自然条件关系。

由于 Chameleon 没有生成器/来源元数据，无法判断 0.5880 是广泛弱信号，
还是少数子来源产生的平均结果。

## 六、下一步

不应在这 512+512 张 test 上翻转特征或重新选择子带。合理的下一阶段是
另建开发拆分并预注册：

1. 以 \(T_{GM}\) 为跨域基线，优先研究无符号或对称的条件失配；
2. 用多个真实来源训练 predictor 或做 real-only reference adaptation；
3. 将生成器/数据来源元数据加入评估，报告 Macro-AUROC；
4. 任何由本次 `j2_D` 反转启发的新模型，都必须在新的 Chameleon
   holdout 或第三个外部数据集确认。

