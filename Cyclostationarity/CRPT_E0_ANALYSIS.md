# CRPT E0：固定阈值条件残差枢轴实验

## 结论

CRPT E0 的四项预注册门槛全部通过。在全新、score-blind 的 Chameleon
留出集（1024 real + 1024 fake）上，冻结分数取得：

- AUROC 0.6593，95% bootstrap CI 为 [0.6357, 0.6828]；
- 相对冻结 \(T_{GM}\) 的配对 AUROC 增量为 \(+0.0528\)，95% CI 为
  \([+0.0312,+0.0748]\)；
- 固定阈值下 real FPR 为 10.64%，fake TPR 为 27.64%，balanced
  accuracy 为 0.5850。

这建立了一个有限但真实的结论：**由低频条件预测得到的无符号、尺度自
归一残差几何，比 GenImage 上学习的有符号方向更容易迁移，而且在新来源
上仍保留固定阈值的操作价值。** 它不证明任意开放世界来源上的 5% FPR，
也不证明异常由 U-Net 上下采样或奈奎斯特损失因果产生。

## 冻结算子

对 SWT 的九个高频子带，使用已经通过 real-only gate 的 full-map V4
预测器：

\[
r_k(u)=\operatorname{clip}\left(
\frac{H_k(u)-\widehat{\mu}_k(L_k)(u)}
{\widehat{s}_k(L_k)(u)},-8,8
\right).
\]

每张图只提取五个预先固定的标量。

残差能量为：

\[
f_E=\log\left(\frac{1}{K|\Omega|}
\sum_{k,u}r_k(u)^2+\epsilon\right).
\]

令九维残差向量的空间样本协方差为 \(C\)，并令
\(\widetilde C=KC/\operatorname{tr}(C)\)。跨子带各向异性为：

\[
f_A=\frac{1}{K}\left\|\widetilde C-I_K\right\|_F^2.
\]

令 \(p_i=\lambda_i(C)/\sum_j\lambda_j(C)\)，有效秩缺陷为：

\[
f_R=1-\frac{
\exp\left(-\sum_i p_i\log p_i\right)
}{K}.
\]

对冻结滞后集合 \(\mathcal L\)，空间非白性为：

\[
f_W=\frac{1}{K|\mathcal L|}
\sum_{k,\ell\in\mathcal L}
\operatorname{corr}\bigl(r_k(u),r_k(u+\ell)\bigr)^2.
\]

低频依赖同时考察 SWT approximation 及其两个空间梯度：

\[
f_D=\frac{1}{3K}\sum_k\sum_{
q\in\{L_k,\nabla_xL_k,\nabla_yL_k\}}
\operatorname{corr}(r_k,q)^2.
\]

参考参数只用 ImageNet-real 与 LSUN-real 的各 128 张图拟合：

\[
z_j(x)=
\frac{f_j(x)-\operatorname{median}_{\mathcal D_{\rm ref}}f_j}
{1.4826\,\operatorname{MAD}_{\mathcal D_{\rm ref}}f_j},
\]

\[
T_{\rm CRPT}(x)=
\frac{1}{5}\sum_{j=1}^{5}\min\{z_j(x)^2,25\}.
\]

所有项都平方，因此不依赖 fake 相对 real 的方向。固定阈值为两个真实
来源校准分数的 95% `higher` 分位数的最大值：

\[
\tau=\max\left\{
Q^{\rm ImageNet}_{0.95},
Q^{\rm LSUN}_{0.95}
\right\}=6.5819402.
\]

## 数据隔离

协议先写入 `crpt_e0_protocol.json`。在读取任何 fake 图前，仅使用真实
图完成三段互斥处理：

| 阶段 | ImageNet | LSUN | 用途 |
|---|---:|---:|---|
| reference fit | 128 | 128 | 中位数与 MAD |
| threshold calibration | 128 | 128 | 固定阈值 |
| held-out real gate | 128 | 64 | FPR 审计 |

held-out real gate 的 ImageNet FPR 为 6.25%，LSUN FPR 为 0%，总体
FPR 为 4.17%，通过预注册的每来源 10% 和总体 7.5% 上限。此时才生成
新的 Chameleon 清单。该清单排除了 5928 个父实验图像路径及精确内容，
选择时没有计算任何分数。

## Chameleon 主结果

| 分数 | AUROC | 95% CI | AP |
|---|---:|---:|---:|
| \(T_{\rm CRPT}\) | **0.6593** | [0.6357, 0.6828] | 0.6452 |
| \(T_{GM}\) | 0.6064 | [0.5819, 0.6314] | 0.6104 |
| \(T_{GMN}\) | 0.5879 | [0.5632, 0.6130] | 0.5692 |

四项冻结门槛均通过：

1. CRPT AUROC 的 CI 下界高于 0.5；
2. CI 下界高于预注册的 useful-signal 界 0.6；
3. 固定阈值 balanced accuracy 高于 0.55；
4. CRPT 相对 \(T_{GM}\) 的配对增量 CI 下界高于零。

外部 real FPR 从已知域总体的 4.17% 上升到 10.64%，说明枢轴化只完成
了一部分；当前阈值具有操作价值，但还不是来源无关的 5% FPR 保证。

## 分量审计

后验诊断中，五个单分量 AUROC 分别为：

| 分量 | AUROC |
|---|---:|
| log residual energy | 0.6151 |
| covariance anisotropy | 0.6182 |
| effective-rank deficit | 0.6251 |
| spatial whiteness | 0.5536 |
| low-frequency dependence | 0.6267 |

CRPT 与 \(T_{GM}\) 的 Pearson 相关只有 0.379，说明提升并非简单复制旧
的条件 MSE gain。虽然 spatial whiteness 单独较弱，删除它后整体 AUROC
降至 0.6415；其余 leave-one-out AUROC 在 0.6550–0.6625，表明主要
收益来自多个约束的互补，而不是一个单独的极端特征。这些均为
post-hoc 解释，不用于修改 E0 分数。

## GenImage 次要诊断

在已经用于开发的 GenImage validation 上，CRPT 六生成器 Macro-AUROC
为 0.6630，最差生成器 ADM 为 0.4976。GLIDE 为 0.9433，
Midjourney 为 0.7870，而 VQDM、SD-v5、Wukong 较弱。这不是独立确认，
但说明 CRPT 的优势更接近跨来源聚合稳健性，而不是对每种生成器都强。

## 科学解释与下一步

E0 支持的是统计链条：

\[
\text{低频条件预测}
\longrightarrow
\text{标准化高频残差}
\longrightarrow
\text{联合几何失配}
\longrightarrow
\text{可迁移检测信号}.
\]

它没有完成因果链条：

\[
\text{U-Net 多速率操作}
\Longrightarrow
\text{奈奎斯特信息损失}
\Longrightarrow
\text{CRPT 异常}.
\]

因此 D1 不应在本次 Chameleon 结果上重调权重。下一次确认应锁住现有
算子，增加更多 real-only 来源来检验阈值 FPR；同时把生成器来源可识别
的全新数据作为 macro endpoint。若要验证奈奎斯特机制，则应另外做
配对 decoder 干预，而不能用当前 AUROC 反推因果。

## 复现

```powershell
conda activate EIT
cd D:\OOD\Cyclostationarity
python run_crpt_e0_real_gate.py
python prepare_crpt_e0_chameleon_manifest.py
python run_crpt_e0_external.py
python analyze_crpt_e0.py
python -m pytest -q
```

关键输出位于：

- `outputs/crpt_e0_real_gate/`
- `outputs/crpt_e0_chameleon/`

