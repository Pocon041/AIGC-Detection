# LPICS P0b 正式 real-only 结果

_冻结协议下的 nuisance-orthogonal descriptor contrast（NODC）机制验证，2026-07-31_

---

## 📋 结论摘要

LPICS P0b 在 720 张、五个来源、全部预登记为真实图像的样本上完成正式运行，**所有预注册的 real-only 门槛均通过**。运行记录中的外部来源或生成器访问次数为 `0`；P0b 没有访问 GenImage fake、Chameleon 或 DDA-COCO，也没有使用任何 fake 结果拟合方向、选择模型、校准阈值或修补协议。

本轮建立的是一个严格受限的结论：在真实图像残差上构造的 matched multirate 干预中，90 维 NODC 描述子能够提取与 generic low-pass 变化近乎解耦、跨来源和跨相位稳定的 surrogate alias 方向，并在独立真实图门控集上保持低误报。它**尚未证明**该方向会迁移到真实生成图，更没有产生 GenImage 或 Chameleon 检测结果。

机器可读主结果见 [`real_only_metrics.json`](outputs/realonly_lpics_p0b/real_only_metrics.json)，冻结协议见 [`lpics_p0b_protocol_v1.json`](lpics_p0b_protocol_v1.json)。

## ⚙️ 冻结算子与数据

### NODC 分数

每个图像视图先生成 90 维 shape-only 描述子：9 个残差子带分别提取 2 个局部协方差特征值 ALR 坐标，再对每个坐标汇聚 5 个分位数，因此

\[
f(x)\in\mathbb{R}^{9\times 2\times 5}=\mathbb{R}^{90}.
\]

`scale_fit` 中的 320 张原始真实图仅用于估计中心 \(c\) 和 trace-preserving shrinkage 协方差白化矩阵 \(W\)。在 `direction_fit` 中，对每个真实来源 \(s\) 估计 matched-direct 低通效应

\[
n_s=\mathbb{E}_s\!\left[W\bigl(f(B)-f(x)\bigr)\right],
\]

由五个单位化 \(n_s\) 的张成空间构成 nuisance 子空间，并固定其正交投影 \(P_\perp\)。随后对每个来源—相位单元估计

\[
a_{s,p}=\mathbb{E}_{s,p}\!\left[W\bigl(f(R_p)-f(B)\bigr)\right],
\qquad
u_{s,p}=\frac{P_\perp a_{s,p}}{\lVert P_\perp a_{s,p}\rVert_2}.
\]

不进行事后符号翻转，20 个固定符号的 \(u_{s,p}\) 等权平均并单位化得到公共方向 \(v\)。最终被动分数固定为

\[
T(x)=v^\top P_\perp W\bigl(f(x)-c\bigr).
\]

主分数不含能量或 log-trace 特征，不做坐标级标准化，不根据 gate 或 fake 结果重新拟合。

### 数据与角色隔离

| **角色** | 每来源图像数 | 总图像数 | 唯一用途 |
| --- | ---: | ---: | --- |
| `scale_fit` | 64 | 320 | 真实中心与协方差白化 |
| `direction_fit` | 16 | 80 | nuisance 子空间与 alias 方向 |
| `intervention_gate` | 16 | 80 | 独立机制与 LOSO paired-win 门槛 |
| `reference_fit` | 16 | 80 | 固定真实阈值 |
| `predictor_gate` | 32 | 160 | 留出真实 FPR 与平移审计 |

五个来源为 `imagenet`、`coco_train`、`lsun`、`flickr2k_hr` 和 `div2k_train_hr`，每来源 144 张。跨角色不存在路径或内容重叠；全部 720 行均登记为 `real`，登记 manifest SHA256 为 `65b2315d7c362ee56ed82af279273768cd61e6e1bd6e1afa090c506991393b10`。

## ✅ 全部门槛审计

### 汇总门槛

| **门槛** | 正式观测值 | 预注册要求 | 结果 |
| --- | ---: | ---: | --- |
| \(\max|\operatorname{mean}_p R_p-B|\) | `0` | \(\le 10^{-12}\) | PASS |
| \(\max|\sum_p A_p|\) | `0` | \(\le 10^{-12}\) | PASS |
| 最小 alias retention | `0.802323287986` | \(\ge 0.25\) | PASS |
| 最小 leave-one-cell-out cosine | `0.942102113252` | \(\ge 0.20\) | PASS |
| 最大 nuisance 正交误差 | `6.476716600299e-16` | \(\le 10^{-10}\) | PASS |
| 最小独立 phase AUROC | `0.98890625` | \(\ge 0.80\) | PASS |
| 最小 alias-minus-generic-LP margin | `0.47328125` | \(\ge 0.20\) | PASS |
| direct-over-alias movement ratio | `0.175014219503` | \(\le 0.50\) | PASS |
| 最小 source-phase paired win | `1.0` | \(\ge 0.70\) | PASS |
| 最小 LOSO held-source cosine | `0.920535434309` | \(\ge 0.20\) | PASS |
| 最小 LOSO paired win | `1.0` | \(\ge 0.70\) | PASS |
| 最大 stage-subband 无效率 | `0.000546391805` | \(\le 0.05\) | PASS |
| 全部组合总体无效率 | `0.000245522553` | \(\le 0.01\) | PASS |
| 最大一像素平移分数差 | `0` | \(\le 10^{-8}\) | PASS |
| 留出真实 source-macro FPR | `0.00625` | \(\le 0.05\) | PASS |
| 留出真实最大单来源 FPR | `0.03125` | \(\le 0.10\) | PASS |

完整模型的 nuisance rank 为 `5`。20 个 source-phase 单元全部具有有效的 raw effect、projected effect 和 leave-one-cell-out direction；最小公共方向 cosine 为 `0.947692841485`。独立 `intervention_gate` 上的 projected-effect alignment 最小 cosine 为 `0.957559791911`，该项按协议仅作为诊断量，不替代独立 AUROC 和 paired-win 门槛。

### 独立相位机制结果

在 80 张独立 `intervention_gate` 真实图上，generic low-pass discriminability 为 `0.515625`。各相位均以 \(B\) 为负类、\(R_p\) 为正类：

| **相位** | \(\operatorname{AUROC}(B,R_p)\) | 相对 generic-LP margin | 五来源最小 paired win |
| --- | ---: | ---: | ---: |
| `r00` | `0.9890625` | `0.4734375` | `1.0` |
| `r01` | `0.9893750` | `0.4737500` | `1.0` |
| `r10` | `0.98890625` | `0.47328125` | `1.0` |
| `r11` | `0.9893750` | `0.4737500` | `1.0` |

原图到 matched-direct 的中位绝对分数位移为 `0.879516784114`，matched-direct 到四相位重建的中位绝对位移为 `5.025401859400`，对应 movement ratio `0.175014219503`。因此本次通过不是由 generic low-pass 位移主导。

### 严格 source-held-out 结果

每个 LOSO fold 均从白化、nuisance span 和公共方向拟合中完全排除被留出的来源；留出来源未参与任何适配。

| **留出来源** | 最小 held-source cosine | 最小 paired win | 拟合排除 |
| --- | ---: | ---: | --- |
| `imagenet` | `0.987457490298` | `1.0` | 是 |
| `coco_train` | `0.976361212865` | `1.0` | 是 |
| `lsun` | `0.920535434309` | `1.0` | 是 |
| `flickr2k_hr` | `0.985958248095` | `1.0` | 是 |
| `div2k_train_hr` | `0.962444839663` | `1.0` | 是 |

## 📊 固定阈值与真实误报

五个 `reference_fit` 来源各自使用 `higher` 方法计算经验 95% 分位数，最终阈值取五个来源分位数的最大值：

\[
\tau=2.1560594764083407,
\qquad \text{positive iff }T(x)>\tau.
\]

| **来源** | `reference_fit` 95% 分位数 | `predictor_gate` FPR | 误报数 / 32 |
| --- | ---: | ---: | ---: |
| `imagenet` | `2.156059476408` | `0` | `0 / 32` |
| `coco_train` | `1.662023331013` | `0` | `0 / 32` |
| `lsun` | `0.811797857685` | `0` | `0 / 32` |
| `flickr2k_hr` | `1.192932575276` | `0.03125` | `1 / 32` |
| `div2k_train_hr` | `1.380828358320` | `0` | `0 / 32` |

160 张独立 `predictor_gate` 真实图的 source-macro FPR 为 `0.00625`；五个来源均满足单来源 FPR 不超过 `0.10` 的冻结要求。这里的 FPR 只适用于当前登记真实来源和冻结拆分，不应外推为任意开放世界来源的覆盖保证。

## 🔍 与 P0 失败的对比

P0 使用二维局部 patch shape 方向，alias 与 matched-direct nuisance 近乎共线，无法通过机制门槛。P0b 没有降低门槛，而是按照 P0 的失败诊断，改用 90 维 image-level shape 分位数描述子，并在真实协方差白坐标中显式删除完整五来源 low-pass nuisance span。

| **关键量** | P0 | P0b | 变化后的判断 |
| --- | ---: | ---: | --- |
| 最小 retention | `0.1274806424` | `0.8023232880` | 从 FAIL 到 PASS |
| 最小 phase alias AUROC | `0.53078125` | `0.98890625` | 从 FAIL 到 PASS |
| 最小 alias-minus-LP margin | `-0.2678125` | `0.47328125` | 从反向混淆到显著正 margin |
| direct-over-alias movement ratio | `14.52598` | `0.17501422` | 从 low-pass 主导到 alias 位移主导 |
| 最小 source-phase paired win | `0.625` | `1.0` | 从 FAIL 到 PASS |

这说明 P0 的失败不是“matched surrogate 中完全没有可分信息”，而是低维方向无法把 alias 变化与 generic low-pass 变化分开。P0b 证明了所测试的高维线性 nuisance-null 表征能够完成这一步，但该解释仍限定在真实图上的确定性 surrogate 干预，不能直接等同于生成模型因果机制或生成图检测能力。

## 🎯 科学边界与下一步决策

当前可以声称：P0b 的冻结 NODC 算子通过了 real-only 的方向几何、独立机制、五折 source-held-out、数值稳定、平移不变和留出真实 FPR 门槛。因此，协议允许将这一**完全冻结**的分数做一次 GenImage 评估。

当前不能声称：生成图一定沿该 surrogate alias 方向偏移；Nyquist 理论保证每张最终生成图存在固定可见伪影；P0b 已具有跨生成器检测泛化性；或者 Chameleon zero-shot 已经成立。

下一阶段只允许一次冻结后的 GenImage 读出，成功标准预先固定为：

\[
\operatorname{MacroAUROC}>0.7527,
\qquad
\min_g\operatorname{AUROC}_g\ge 0.60.
\]

两项必须同时满足。若任一条件失败，则停止 LPICS/NODC 方向，不允许根据 fake 结果修改描述子、方向、nuisance span、阈值、符号或门槛，也不允许进行 fake-directed repair。**Chameleon 在该决策阶段继续禁用**，不得用于选择、校准或修补方法。

## 🔐 可复现性与完整性哈希

### 冻结实现与模型

| **工件** | SHA256 |
| --- | --- |
| [`lpics_p0b_protocol_v1.json`](lpics_p0b_protocol_v1.json) | `36d264a6c90bece26dda8c9c2ca8531815daefbf26ebb2c747bf86e8043b1fc3` |
| [`LPICS_P0B_PROTOCOL_V1.md`](LPICS_P0B_PROTOCOL_V1.md) | `f557482ff22fd143e8b72c17df69f8450a6f54f219a7a7c427d583ffe341f038` |
| [`run_realonly_lpics_p0b.py`](run_realonly_lpics_p0b.py) | `97b7e026507db466afe75889712b08f3d82ce99dd0dcd558aab813425aa0dabe` |
| [`cyclo_pilot/lpics_nodc.py`](cyclo_pilot/lpics_nodc.py) | `18c68291c63d901447db94598cbdcaac412c11334a30e14e2b5d304424846ba8` |
| [`lpics_nodc_model.npz`](outputs/realonly_lpics_p0b/lpics_nodc_model.npz) | `dfcb224ac8f63d5b0dfa3b84d6d4cefce365323e8b0196dd2a9d7a1d149a6b4d` |
| [`real_only_metrics.json`](outputs/realonly_lpics_p0b/real_only_metrics.json) | `352b59265e302e0a5b944a17ea0e30584d36982813ebaf5388632e545b43742d` |

继承的 P0 协议 SHA256 为 `a8030b1d37a46240951dec27ee581af1b05650e4a7f6d3db3efadb50a8d92425`，P0 real-only metrics SHA256 为 `159edbcd87d7a688121cb61f92b93ffd1b31ffefe1e8049afb82bf06ce4ba807`。

### 正式 CSV 输出

| **文件** | 行数 | SHA256 |
| --- | ---: | --- |
| [`real_crosswalk.csv`](outputs/realonly_lpics_p0b/real_crosswalk.csv) | 720 | `64a076aecd148d5b0f3fb1d1d62b1ed493ceff69430079716495d34c4c48f6de` |
| [`mechanism_gate_scores.csv`](outputs/realonly_lpics_p0b/mechanism_gate_scores.csv) | 80 | `0e13d7e020c9ec0316ce82383da340d587042b06a9b58aeefc03a7717297e076` |
| [`loso_source_phase_gate.csv`](outputs/realonly_lpics_p0b/loso_source_phase_gate.csv) | 20 | `f138699a889f754c9406e66de519b22699df26647e49ce9156f54437b2c21b94` |
| [`translation_audit.csv`](outputs/realonly_lpics_p0b/translation_audit.csv) | 30 | `88a0027367dbfa8e8c95412dc53143e66496c8761036263b1a9d1bded2d42968` |
| [`threshold_calibration_scores.csv`](outputs/realonly_lpics_p0b/threshold_calibration_scores.csv) | 80 | `befc2dc9282aba1abdd253b044f16e7af151992f7be56fdeddb2534d2a926623` |
| [`heldout_real_scores.csv`](outputs/realonly_lpics_p0b/heldout_real_scores.csv) | 160 | `31fd3fa432384d212f56c47ef15e6eeedfaf89a4e65286ca15f785de46bbd8af` |
