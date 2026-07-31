# LPICS P0b GenImage v1 一次性冻结评估

_冻结日期：2026-07-31；本文件写入时尚未计算任何 GenImage fake 描述子、分数或 AUROC。_

## 结论边界

本阶段只回答：完全由真实图和解析 matched-surrogate 拟合出的 LPICS P0b NODC 单侧分数，能否在不做任何目标域适配的情况下迁移到六类未见生成器。

该 cohort 与 720 张 P0b registered real 的内容哈希交集为 `0`。但 P0b real-only 拟合中使用过其他 ImageNet 真实图，因此本结果只能称为 **content-disjoint、generator-unseen transfer**，不能称为严格 real-domain zero-shot。Chameleon 不在本程序的输入面中；DDA-COCO 保持禁用。

## Real-only 解锁与补充审计

独立审计发现原 P0b 输出有三处可复现性缺口：遗漏登记 `lpics_contrast.py` 哈希、未以 sidecar 锚定全部正式结果、numerical gate 未把 `reference_fit` 与 `predictor_gate` 汇入最终合计。未改模型、方向、阈值或数据的 evaluation-freeze preflight 已补齐这些审计项：

- 720/720 个 descriptor cache 工件通过身份、载荷指纹和文件哈希验证；
- 五角色总体 invalid ratio：`0.00019700351731601732 <= 0.01`；
- 最大阶段—子带 invalid ratio：`0.0005463918050130208 <= 0.05`；
- P0b model、P0/P0b protocol、全部正式 CSV 和固定阈值绑定正确；
- 固定阈值仍为 `2.1560594764083407`，严格比较 `score > threshold`；
- sidecar 记录 `passed=true`，没有重新计算模型或阈值，也没有读取外部数据内容。

## 固定 cohort

Manifest 共有 896 行，顺序固定：128 张 real，以及 `adm`、`glide`、`midjourney`、`sdv5`、`vqdm`、`wukong` 各 128 张 fake。构建器只从历史 CSV 加载 `path`、`label`、`generator`，忽略所有历史特征列；随后只登记文件 SHA256、大小、格式和 EXIF 转正尺寸。

- Manifest SHA256：`8673d43a432de971ec08215e5f09a395536ea998ed7555d50494d5fd7b5b4478`
- Semantic SHA256：`d076b4098e6b8c0e12dd08d3d5dab763710ff5d1e2c01d57436fb87a0e4e33c5`
- Ordered content fingerprint：`c49e9e88567802e7a56f602a2db58ae9d4415f8d37b915c0fc402ac2f1c6bb6c`
- 路径重复：`0`；内容重复：`0`；P0b real 内容交集：`0`

## 冻结算子

唯一主视图为 native：EXIF 转正、RGB、无 resize 的 256 中心裁剪、BT.601 Y、冻结 SWT 条件均值预测器，然后形成九个 signed residual：

\[
r_k=H_k-\widehat\mu_k(L).
\]

预测尺度不参与本算子。九个残差使用 P0 冻结的 real median/MAD 标准化，每侧再裁 32 像素，提取 stride-1 的 90D shape-only ALR 分位数描述子。分数严格为

\[
z=(f-c)W,
\qquad
z_\perp=z-(zN^\top)N,
\qquad
T=z_\perp^\top v.
\]

禁止 `abs(T)`、符号翻转、分数截断、GenImage real 重校准、目标域拟合和特征选择。

统一 JPEG Q75/4:2:0 只作为预注册 codec sensitivity 诊断。它使用同一模型与 native 阈值，不能参与或改变 Go/No-Go。

## 一次性判据

每个生成器都与共同的 128 张 real 计算 signed AUROC。唯一成功条件为两项同时成立：

\[
\operatorname{MacroAUC}_{\mathrm{native}}>0.7527,
\qquad
\min_g\operatorname{AUC}_{g,\mathrm{native}}\ge 0.60.
\]

同时只作报告、不参与调参：native 固定阈值 real FPR、总体 fake TPR、六个生成器 TPR，以及完整 Q75 诊断表。

若任一主条件失败，停止 LPICS/NODC，不允许使用 fake 结果修补。仅在两项均通过后，才允许另建完全冻结、target-unadapted 的 Chameleon runner。

## 运行完整性

评估器在打开目标图字节前依次验证：本协议、P0b evaluation-freeze、全部依赖代码、冻结模型、P0 protocol、checkpoint 内部协议、设备与运行时。随后先用登记内容哈希完成训练交集检查，再逐文件重哈希。缓存身份包含当前 runner SHA、协议、manifest、sidecar、checkpoint、model、view、全部相关实现和运行环境。正式输出存在时拒绝重跑，并使用 `O_EXCL` 锁拒绝并发执行。

最终无分数 prelaunch 已在下列 runner 上通过：896 个文件身份全部一致，训练内容交集为 `0`，模型为 `(90,)` center、`(5,90)` nuisance basis。随后仅用 manifest 第一行 real 完成不打分 smoke：native 与 Q75 均得到有限 `(90,)` 描述子，invalid count 均为 `0`；未打开任何 fake 描述子。

| 工件 | SHA256 |
| --- | --- |
| `lpics_p0b_genimage_v1_protocol.json` | `daefbfd580efa244201bea9b35544f62fa2e9ba7bb420bcc408d8767c58c0a14` |
| `run_lpics_p0b_genimage_v1.py` | `7a1c943a08c8289c33cea8f95b52271e91ba244aa647203f82f7a9d774c90b08` |
| `tests/test_run_lpics_p0b_genimage_v1.py` | `9e76ff79002a62b80859f7822ba8778269bf16f3ce7535e54388ff060686c981` |
| `evaluation_freeze_v1.json` | `ff20ea9f0051625cd19a7f0e0ffd5ce40514b41ffbafe658eb9d2324539f4947` |
| `lpics_nodc_model.npz` | `dfcb224ac8f63d5b0dfa3b84d6d4cefce365323e8b0196dd2a9d7a1d149a6b4d` |
| Predictor checkpoint | `534bef3e5597ff6bdc101b9fc085146c737ee8be2b9119ba615fb1bf78aed142` |

相关最终测试：`37 passed`。独立静态复审确认数学方向、决策隔离、无适配路径、目标访问顺序、cache identity 与 one-shot 锁均无剩余阻断项。

过程透明性说明：协议冻结前，一次只读设计调查中的宽范围文本搜索曾命中既有文件里包含 “Chameleon” 的文本行；没有打开 Chameleon 图像、解析结构或读取/使用分数与指标。正式评估器无 Chameleon 路径面，本次 incident 不作为目标评估证据。
