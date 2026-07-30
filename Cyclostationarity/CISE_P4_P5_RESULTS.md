# CISE-P4/P5：异方差、相位平均与独立复核

_Cyclostationarity 项目研究记录 — 2026-07-30_

## 最终判断

P4/P5 没有取代 P3，反而明确了三条方法边界：

\[
\boxed{
\begin{aligned}
&\text{条件尺度可以在真实图上校准正确，却削弱开放域生成信号；}\\
&\text{四相位平均在单个外部开发块上有效，但未独立复现；}\\
&\text{一次 Chameleon 确认不足以估计稳定的外部 AUROC。}
\end{aligned}
}
\]

当前最稳妥的主算子仍是冻结 P3，但其证据强度应下调：P3 在两个互斥、
各 512 real + 512 fake 的 Chameleon 块上分别为 0.6928 和 0.6417，
合并 AUROC 为 **0.6670**。因此应将其定位为中等强度、阈值相对稳定的
开放域信号，而不是稳定在 0.69 左右的通用检测器。

## P4：四相位异方差条件创新

P4 对 P3 做了两个结构改动：

1. patch 起点使用 \((0,0),(0,8),(8,0),(8,8)\) 四个相位；
2. 共享 MLP 同时预测条件均值和尺度：

\[
(\widehat\mu(L),\widehat s(L))
=
\operatorname{MLP}(L),
\qquad
\widehat s=\operatorname{softplus}(a)+0.05.
\]

训练使用正确的完整 Gaussian NLL：

\[
\mathcal L_{\mathrm{NLL}}
=
\frac12
\left[
\frac{(H-\widehat\mu)^2}{\widehat s^2}
+
2\log \widehat s
\right],
\]

并加入 0.1 倍 SmoothL1 均值损失。正号的 \(2\log s\) 保证
\(s\rightarrow\infty\) 时损失上升，不能靠无限放大尺度逃避误差。

### Real-only predictor gate

异方差预测器本身训练成功：

| 审计量 | 结果 |
|---|---:|
| 条件均值相对 MSE 改善 | **74.71%** |
| 改善的高频目标 | **5/5** |
| 条件 NLL 相对无条件改善 | **124.68%** |
| 五目标残差二阶矩范围 | **0.91–1.06** |
| \(\widehat s>5\) 比例 | **0%** |

这说明 P4 的负结果不能归因于均值没学会、尺度无限膨胀或数值失准。

### 冻结开发结果

| 数据 | 条件尺度分支 | P4 与谱尾 smooth-max |
|---|---:|---:|
| GenImage Macro | **0.7910** | 0.7872 |
| GenImage 最低生成器 | **0.6885** | 0.6857 |
| DDA Macro | 0.5219 | 0.5272 |
| 旧 Chameleon | **0.6631** | 0.6614 |

P4 未达到预注册的 GenImage 0.79 融合门槛和 Chameleon 0.68 门槛，
因此为 No-Go，没有生成 P4 确认集。

## 2×2 结构归因

在 P4 No-Go 之后，固定同一网络权重，做
“单相位/四相位 × 只减均值/再除尺度”的事后归因：

| 结构 | GenImage Macro | 最低生成器 | DDA | 旧 Chameleon |
|---|---:|---:|---:|---:|
| 单相位，只减 \(\mu\) | 0.7941 | 0.7103 | 0.5088 | 0.6800 |
| 四相位，只减 \(\mu\) | 0.7879 | 0.6865 | 0.5237 | **0.7121** |
| 单相位，除 \(\widehat s\) | **0.7980** | **0.7184** | 0.5081 | 0.6559 |
| 四相位，除 \(\widehat s\) | 0.7910 | 0.6885 | 0.5219 | 0.6631 |

控制相位后，尺度标准化提高 GenImage 约0.004，却使 Chameleon 下降
0.024–0.049。最合理的解释是：

> \(\widehat s(L)\) 正确学习了真实图中“哪些内容允许更大高频波动”，
> 但生成异常也集中在相同的复杂内容区域；除以尺度会同时压低异常证据。

四相位平均在均值残差下将旧 Chameleon 从0.6800提高到0.7121，说明
网格起点确实是 nuisance；但该结果发生在看过旧外部标签之后，只能生成
P5 假设，不能作为确认。

## P5：四相位条件均值

P5 冻结为：

\[
r_p=H_p-\widehat\mu(L_p),
\]

不除以 \(\widehat s\)，四相位分别汇总45维图像统计后取平均，并使用
相同的三真实来源稳定性和六生成器同向性规则。尺度头仅作审计。

P5 固定选择20个坐标，开发结果为：

| 指标 | 结果 |
|---|---:|
| 内部 real heldout FPR | 2.50% |
| GenImage Macro | **0.7879** |
| GenImage 最低生成器 | 0.6865 |
| DDA Macro | 0.5237 |
| 旧 Chameleon | **0.7121** |

这些门槛全部通过后，才排除历史6,802个 Chameleon 路径及内容哈希，
选择第五块 512 real + 512 fake。

### 第五块独立确认

| 指标 | P5 |
|---|---:|
| AUROC | **0.6520** |
| 95% CI | [0.6183, 0.6849] |
| Average precision | 0.6386 |
| 固定阈值 real FPR | **17.77%** |
| 固定阈值 fake TPR | 33.01% |
| Balanced accuracy | 0.5762 |

AUROC、AUROC 下界和 FPR 三项门槛失败，因此 P5 必须记为 **FAIL**。
旧 Chameleon 的0.7121不能继续作为 P5 泛化结论。

## 同图 P3 审计与证据校准

冻结 P3 未参与第五块选样。P5失败后将 P3 同图运行：

| 第五块分数 | AUROC |
|---|---:|
| P3 条件局部分支 | 0.6365 |
| P3 谱尾分支 | 0.6210 |
| P3 smooth-max | **0.6417** |
| P5 | **0.6520** |

P5 相对 P3 的同图差为0.0102，配对95% CI
[-0.0028, 0.0239]，不能证明 P5 更优。

P3 在两块互斥确认样本上的结果为：

| P3 证据 | AUROC | 固定阈值 real FPR |
|---|---:|---:|
| 第四块 | 0.6928 | 9.38% |
| 第五块 | 0.6417 | 9.77% |
| 两块合并，1024+1024 | **0.6670** | — |

排序性能有明显块间波动，但固定阈值 FPR 几乎不变。这说明 P3 的真实分数
校准比 P5 稳定，fake 难度或构成变化则显著影响 AUROC。

## 对下一阶段的含义

当前不应继续在同一旧 Chameleon 块上搜索 patch 相位、尺度指数或融合
权重。P4/P5 已经证明，这样很容易得到0.71的开发结果而在新块退化。

更可信的下一阶段应转向：

1. 将多个互斥外部来源定义为环境，做 leave-one-environment-out
   结构选择，而不是对一个外部块优化；
2. 将 P3 的固定阈值真实校准与排序学习分开，保持 real FPR 约束；
3. DDA 继续由独立重建专家处理，不强迫一个频谱方向同时覆盖完整生成和
   对齐 VAE 重建；
4. 新结构必须在新的生成器级数据上报告 Macro-AUROC，Chameleon
   只能提供聚合来源证据。

## 关键文件

- `cise_p4_protocol.json`
- `outputs/cise_p4_dev/metrics.json`
- `outputs/cise_p4_ablation/metrics.json`
- `cise_p5_protocol.json`
- `outputs/cise_p5/metrics.json`
- `cise_p5_confirmation_protocol.json`
- `outputs/cise_p5_confirmation/metrics.json`
- `outputs/cise_p5_confirmation/paired_p3_audit.json`
- `outputs/cise_p3_on_p5_holdout/metrics.json`
