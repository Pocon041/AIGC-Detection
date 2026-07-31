# LPICS P0b GenImage v1 正式结果

_冻结一次性评估，2026-07-31_

## 最终结论

\[
\boxed{\text{LPICS/NODC: NO-GO}}
\]

native 主视图的预注册结果为：

\[
\operatorname{MacroAUC}=0.42047119140625,
\qquad
\min_g\operatorname{AUC}_g=0.3406982421875.
\]

冻结成功条件要求：

\[
\operatorname{MacroAUC}>0.7527,
\qquad
\min_g\operatorname{AUC}_g\ge0.60.
\]

两项均失败。因此停止 LPICS/NODC，不允许根据本次 fake 结果翻转方向、取绝对值、重校准阈值、修改描述子或重新拟合。`chameleon_unlock_allowed=false`；Chameleon 继续保持不可用。

## 六生成器结果

所有 AUROC 均以 fake 为正类、冻结的单侧高分为 fake、并列权重为 0.5。

| 生成器 | native AUROC | native TPR | Q75 AUROC | Q75 TPR |
| --- | ---: | ---: | ---: | ---: |
| ADM | `0.4734497070` | `1/128` | `0.4642944336` | `0/128` |
| Glide | `0.4304199219` | `6/128` | `0.2874145508` | `2/128` |
| Midjourney | `0.3522949219` | `2/128` | `0.3465576172` | `0/128` |
| SD-v1.5 | `0.4318237305` | `0/128` | `0.4959106445` | `0/128` |
| VQDM | `0.3406982422` | `0/128` | `0.3906250000` | `0/128` |
| Wukong | `0.4941406250` | `2/128` | `0.5548095703` | `2/128` |

native 固定阈值结果：

- real FPR：`0/128 = 0`；
- fake TPR：`11/768 = 0.0143229167`；
- Macro-AUROC：`0.4204711914`；
- 最差生成器 AUROC：`0.3406982422`。

Q75 是不参与决策的 codec sensitivity 诊断：

- real FPR：`0/128 = 0`；
- fake TPR：`4/768 = 0.0052083333`；
- Macro-AUROC：`0.4232686361`；
- 最差生成器 AUROC：`0.2874145508`。

## 失败意味着什么

P0b 在真实图 matched-surrogate 上曾得到接近 0.99 的相位 AUROC，并通过 retention、LOSO、nuisance projection、平移和真实 FPR 门槛；但这些证据只证明解析干预在描述子空间中存在稳定方向，不能证明真实生成图沿同一个固定符号方向偏移。

本次结果进一步排除了两个表面解释：

1. **不只是阈值过严。** 六个 native signed AUROC 均未达到 0.5 左右的可用排序，故问题发生在排序方向/表征迁移，而不只是阈值校准。
2. **不只是 native 编解码差异。** Q75 的 Macro-AUROC 仍只有 `0.4233`，并未恢复迁移。

因此当前可以否定的是：

> 一个由 `matched R-B` 均值效应导出的、线性的、固定单侧的 90D nuisance-null 方向，能够作为跨生成器被动检测分数。

当前不能否定的是：

> 生成管线的采样链会改变完整的条件 range/null 联合分布、双侧 typicality、跨尺度依赖或受控响应曲线。

下一条路线不能再从 surrogate 猜测一个“fake 应该更大”的均值方向，而应只用真实图拟合完整条件分布，并用双侧 PIT/typicality 或条件伪似然异常度评分。同时必须吸收既有 CMI 失败：仅证明条件依赖可学习，也不代表 fake 会沿“依赖更弱”这一单侧方向变化。

## 完整性审计

- exact 896 行：128 real，六个生成器各 128 fake；
- 与 720 张 P0b registered real 的内容哈希交集为 `0`；
- native/Q75 各 896 个新缓存，均为 `896 misses / 0 hits`；
- 缓存只含 90D 描述子和 invalid audit，不含 score；
- `genimage_fit_count=0`；
- `genimage_calibration_count=0`；
- `score_sign_flip_count=0`；
- 固定阈值保持 `2.1560594764083407`；
- 正式 one-shot 锁已正常移除；
- stderr 为空；
- Chameleon 与 DDA-COCO 正式访问计数均为 `0`。

独立审计从 `scores.csv` 重算了全部 AUROC、FPR 和 TPR，数值与 `metrics.json` 完全一致。即使违规做一次全局符号翻转，native 的 Macro/Min 也仅为 `0.57953/0.50586`，仍无法通过门槛；逐生成器选方向则属于测试集泄漏，禁止使用。

## 工件哈希

| 工件 | SHA256 |
| --- | --- |
| `metrics.json` | `fe1facb7cc0f23e212f8df9fb93a945ed06676a811b1333141f48d5f8813e09c` |
| `scores.csv` | `20f1478561fd9dacbd494c587c3a7f6ce468afe1bd3806f978590b56c8648552` |
| `report.md` | `9cce075ee5d9ab878cddbfc1034de3e2ac33e02fb253244229df78c0304fa8b0` |
| Evaluation protocol | `daefbfd580efa244201bea9b35544f62fa2e9ba7bb420bcc408d8767c58c0a14` |
| Evaluation runner | `7a1c943a08c8289c33cea8f95b52271e91ba244aa647203f82f7a9d774c90b08` |
| Frozen NODC model | `dfcb224ac8f63d5b0dfa3b84d6d4cefce365323e8b0196dd2a9d7a1d149a6b4d` |

历史 `0.7527` 竞争门槛来自使用 Q75 预处理的方法，而本方法主视图为 native，二者预处理并不相同；协议已在运行前披露。由于本次 native 和 Q75 都远低于门槛，这一比较限制不改变 NO-GO 判断。
