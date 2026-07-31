# Cyclostationarity analytic pilot

_解析频率机制、条件频谱创新与 codec-controlled 生成图检测实验_

---

## 📋 仓库范围

本目录只提交可复现所需的源码、冻结协议、测试和研究结论。数据集、模型
权重、逐图分数、运行日志与 `outputs/` 均由 `.gitignore` 排除。

| 模块 | 作用 | 当前定位 |
| --- | --- | --- |
| `cyclo_pilot/` | 解析频率、条件残差与校准算子 | 公共实现 |
| `tests/` | 数值性质、协议和数据隔离测试 | 提交前必须通过 |
| `*_protocol.json` | 冻结的数据、模型、阈值与声明边界 | 实验注册 |
| `run_*.py` | 各阶段评测入口 | 可复现实验 |
| `train_*.py` | 条件预测器与视觉专家训练 | 不读取目标域 |
| `*_RESULTS.md`、`*_ANALYSIS.md` | 正负结果与适用边界 | 研究记录 |

推荐先阅读
[`OPERATOR_REDESIGN_20260730.md`](OPERATOR_REDESIGN_20260730.md)，再根据
具体实验查看对应协议。EIT 环境下的基础检查为：

```powershell
conda activate EIT
python -m pytest -q
```

部分冻结协议记录了实验当时的 Windows 数据集路径或 Hugging Face 本地
权重路径。这些字段用于保留原始运行血缘，并不表示新机器可直接复用该
绝对路径；迁移时应提供同一内容哈希对应的数据或权重。`PATCH_MIL_P0`
仍是未批准正式 lock 的预备实验，缺少 lock 文件时按设计不可执行。

## 🔐 严格 zero-shot 状态

现有 R1 使用过旧 Chameleon 真假样本，因此其互斥 Chameleon block
只能视为同来源留出测试，不能称为 source-level zero-shot。新的
[`strict_zs_full_v1_protocol.json`](strict_zs_full_v1_protocol.json)
执行以下隔离：

- 训练仅使用 GenImage-Tiny；
- 阈值仅由独立 COCO 与 LSUN 真实图确定；
- ImageNet 校准项因可能与训练重叠而排除；
- Chameleon 真实图和生成图在最终模型与阈值冻结前均不读取；
- Chameleon 不参与早停、模型选择、阈值调整或后处理设计。

渐进训练清单严格嵌套：

| 阶段 | 训练图像 | 目的 |
| ---: | ---: | --- |
| 25% | 6,137 | 快速验证训练与校准链路 |
| 50% | 12,278 | 检查扩大覆盖后的内部趋势 |
| 100% | 24,560 | 唯一最终模型 |

其中全量训练包含 12,560 张满足 256 输入约束的真实图和 12,000 张六
生成器假图。BigGAN 本地假图均为 128×128，因违反输入协议而不进行插值
扩大。三个阶段均为固定训练轮数；GenImage validation 只报告，不选择
检查点。

## 📊 2026-07-31：SCPG-v4 Deep GMNQ 快速改造

完整结果见
[`SCPG_V4_DEEP_GMNQ_PILOT_20260731.md`](SCPG_V4_DEEP_GMNQ_PILOT_20260731.md)。
在 1,498 张 GenImage 开发图上，线性 GMNQ 与残差 MLP 的固定等权融合
将 Macro-AUROC 从 0.8279 提升到 0.8536；但在不使用目标域校准的历史
Chameleon 512+512 block 上仅为 0.5318，低于 1.5K 线性 GMNQ 的
0.5583。这说明非线性头主要学习了 GenImage 相关组合，不能作为当前
zero-shot 方案保留。

这一检测头使用了 GenImage fake 标签，因此完整方法不是 real-only；只有
冻结的条件高频预测器保持 real-only。下一阶段将研究可微条件创新网络，
避免把空间创新场手工压缩成 18 个标量后再独立分类。

## 📊 2026-07-30：codec-robust 多来源视觉专家与机制分工

最新完整审计见 `OPERATOR_REDESIGN_20260730.md`。原生 ResNet 的
Chameleon 约 0.795 在统一 JPEG Q75 后降至约 0.57，确认存在严重
编码历史捷径。固定双视图一致性微调和四组等概率多来源训练后，R1 在
GenImage Q75 上为 **0.8787**，在排除 8,850 个历史内容的全新
Chameleon 512+512 block 上为 **0.7390**（95% CI
[0.7078, 0.7688]）。

固定阈值 FPR 为 5.47%、TPR 为 21.09%，balanced accuracy 0.5781，
因未严格超过预冻结 0.58 门槛，协议 verdict 仍为 FAIL。D2b 在 DDA
重建型伪造上为 0.6070，但在 Web 上接近随机；强制单标量融合已经被
新 block 否定。因此当前推荐输出 R1 完整生成证据与 D2b 重建证据两个
独立 p-value，P3 只作为条件频谱解释分支。

## 📊 2026-07-29：SCPG 有符号条件增益

最新结果见 `SCPG_BREAKTHROUGH_ANALYSIS.md`。原 CPG 的径向异常距离在
LSUN/ADM 上失败后，将九个子带的条件预测增益保留符号并投影到冻结共享
方向，得到外部五来源 Macro-AUROC 0.7271
（95% CI 0.6909–0.7624）。相关文件：

- `scpg_v1_protocol.json`
- `run_scpg_v1.py`
- `outputs/scpg_v1/report.md`
- `outputs/scpg_v1/metrics.json`
- `cpg_chameleon_zeroshot_v1_protocol.json`
- `outputs/cpg_chameleon_zeroshot_v1/report.md`

该结果允许进入独立来源确认，但不构成 Nyquist/U-Net 因果证明。

## 📊 2026-07-29：GenImage 指标提升

`GENIMAGE_IMPROVEMENT_ANALYSIS.md` 汇总了 GenImage-Tiny 上的进一步
开发。统一 Q75 条件下，六生成器 Macro-AUROC 从径向 CPG 的 0.7260
提高到条件增益 max-experts 的 0.7794。主要文件：

- `scpg_v2_genimage_protocol.json`
- `outputs/scpg_v2_genimage/report.md`
- `scpg_experts_v1_protocol.json`
- `outputs/scpg_experts_v1/report.md`
- `scpg_local_v1_protocol.json`
- `outputs/scpg_local_v1/report.md`

手工局部分位数模型在 val 上下降到 0.7324，已作为负结果保留。

这个目录验证一个可证伪的机制假设：

> 潜空间生成模型的神经解码器重采样，是否在像素域产生区别于普通
> resize、JPEG 和自然成像过程的多尺度联合循环统计结构？

当前阶段只实现解析特征和 real-only 校准，不训练 MAE，也不训练真假
分类器。

## 📋 已实现

- 原分辨率读取，主实验不进行插值缩放；
- 整数坐标重叠窗口；
- 二维 magnitude-squared cyclic coherence；
- RGB 跨通道相对循环相位的圆统计量；
- 多相傅里叶非零模态；
- PSD 与邻域相关性对照；
- discovery / calibration / test 严格分离；
- 对候选频率最大统计量进行有限样本 conformal 校准；
- JPEG、普通 resize、全局相位随机化快速控制组；
- 按生成器报告结果。

另外提供 `run_multirate_sanity.py`，使用平稳随机纹理快速检查不同插值
滤波是否会改变目标周期的循环相干性。

GenImage-Tiny 的自然图在不同生成器目录中存在重复来源，因此代码只从
一个指定目录抽取 canonical real images，避免将副本当成独立样本。

## ⚙️ EIT 环境运行

在 PowerShell 中：

```powershell
conda activate EIT
cd D:\OOD\Cyclostationarity
python -m pytest -q
python run_pilot.py --data-root D:\Genimage-Tiny
```

也可以不激活 shell，直接运行：

```powershell
conda run -n EIT python run_pilot.py --data-root D:\Genimage-Tiny
```

默认配置约处理两百余张主实验图和少量控制图。如果希望先做烟雾测试：

```powershell
conda run -n EIT python run_pilot.py `
  --real-discovery 8 --real-calibration 8 --real-test 8 `
  --fake-per-generator 4 --control-per-group 1 `
  --output outputs\smoke
```

快速正式 pilot：

```powershell
conda run -n EIT python run_pilot.py `
  --real-discovery 48 --real-calibration 48 --real-test 48 `
  --fake-per-generator 24 --control-per-group 4 `
  --output outputs\quick_pilot
```

统一输出编码的敏感性分析（重新在该条件下拟合 real reference）：

```powershell
conda run -n EIT python run_pilot.py `
  --primary-transform jpeg95 --controls `
  --real-discovery 32 --real-calibration 32 --real-test 32 `
  --fake-per-generator 16 `
  --output outputs\jpeg95_sensitivity
```

这只能统一最终输出编码，不能消除真实图在数据集构建时已经存在的 JPEG
历史，因此属于敏感性分析，不是严格的 codec 因果控制。

结果包括：

- `features.csv`：每张图的解析特征和处理历史；
- `scores.csv`：测试图的 real-only anomaly score 与 p-value；
- `metrics.json`：总体、各生成器及控制组指标；
- `report.md`：自动生成的简要实验报告；
- `score_distributions.png`：各生成器分数分布。

解析多速率 sanity check：

```powershell
conda run -n EIT python run_multirate_sanity.py
```

冻结后的 Phase A（复用已有图像特征，首次运行会补算循环频率宇宙）：

```powershell
conda run -n EIT python run_phase_a.py
```

固定协议见 `FROZEN_PROTOCOL_V1.md` 和 `protocol_v1.json`。自动结果写入
`outputs/phase_a/`，经审计的科研解释见 `phase_a_analysis.md`。

Phase B 使用冻结的代表性 Stable Diffusion VAE 做 Stage-frequency
mapping：

```powershell
conda run -n EIT python run_stage_mapping.py
```

其独立冻结协议见 `PHASE_B_PROTOCOL_V1.md` 和
`phase_b_protocol_v1.json`，结果审计见 `phase_b_analysis.md`。模型权重
放在本地 `models/`，不会进入 Git。
由于 \(10^{-3}\) 中心差分可能接近 FP16 分辨率，还应执行冻结的 FP32
数值复现：

```powershell
conda run -n EIT python run_stage_mapping.py `
  --dtype float32 --batch-size 4 `
  --output outputs/stage_mapping_fp32_audit
```

Phase C 的最终冻结 acute anti-imaging pilot：

```powershell
conda run -n EIT python run_phase_c.py
```

协议见 `PHASE_C_PROTOCOL_V1.md` 与 `phase_c_protocol_v1.json`。Phase B
使用过的 latent 会被排除，所有标准化与 PSD control 只在独立 discovery
集拟合。

冻结 Phase C 的最终结果为 **NO-GO**：两个主 upsampler 均未呈现可靠的
matched-frequency 选择性抑制。详见 `phase_c_analysis.md` 与
`outputs/phase_c/report.md`。因此 matched decoder training 和
Polyphase MAE 均不授权。

## 🔍 Conditional Spectral Dispersion D0

Phase C NO-GO 后的新假设不再寻找固定周期伪影，而是检验给定小波低频
条件后的高频残差二阶几何。冻结协议见 `D0_PROTOCOL_V1.md` 和
`d0_protocol_v1.json`。

第一步只能运行 real-only predictor gate：

```powershell
conda run -n EIT python run_csd_d0_real_gate.py
```

输出写入 `outputs/csd_d0_real_gate/`。只有报告中的 predictor gate 为
PASS，才授权继续计算 white/calibration geometry；在此之前不得读取
fake-test AUROC。

Gate 通过后运行冻结的 white/calibration real-only geometry：

```powershell
conda run -n EIT python run_csd_d0_geometry.py
```

该阶段拟合 conditional/raw 两条对称白化与 B/E/Q 参考，建立固定
`T_BE`、`T_BEQ` calibration reference，并执行空间 block 与
invalid-shape 数值审计；仍不读取 fake。

数值门槛通过后，GenImage-Tiny 的冻结敏感性测试为：

```powershell
conda run -n EIT python run_csd_d0_fake_test.py
```

测试协议见 `d0_fake_test_v1.json`。该阶段不会根据 fake 标签翻转分数
方向。即使统计门槛通过，GenImage-Tiny 的编码历史混杂也不能单独授权
D1。

冻结结果的无文字、单图流程实例导出：

```powershell
conda run -n EIT python export_csd_d0_examples.py
```

默认从 real、SD-v5、Wukong、ADM 各选择最接近组内冻结
`conditional_T_BEQ` 中位数的实例，输出写入
`outputs/csd_d0_examples/`。所有阶段使用跨实例共享的显示范围，不按单图
单独增强。

### CSD conditional-mean V2 real-only pilot

D0 v1 的均值头存在全局平均池化和异方差 NLL 梯度衰减问题。独立 V2
pilot 不修改已经冻结的 D0 v1，而是仅检验空间对齐、均值单独 MSE
训练能否恢复非零 signed conditional mean：

```powershell
conda run --no-capture-output -n EIT python run_csd_mean_v2_real.py
conda run --no-capture-output -n EIT python run_csd_scale_v2_real.py
conda run -n EIT python export_csd_mean_v2_examples.py
```

两个训练阶段在通过 real-only gate 前均不读取 fake。均值 pilot 使用原
256/64 张真实图拆分和每图每子带 4 个固定位置；尺度阶段冻结已经建立的
均值网络。协议分别见 `csd_mean_v2_protocol.json` 和
`csd_scale_v2_protocol.json`，结果解释见 `CSD_MEAN_V2_ANALYSIS.md`。
无字单图写入 `outputs/csd_mean_v2_examples/`。

### CSD full-map V3

V2 的 \(4\times4\) 独立尺度基线、patch padding 和 stride-4 无重叠
回填会形成固定模 4 相位伪影。V3 改为整图平移等变预测：

```powershell
conda run --no-capture-output -n EIT python run_csd_full_v3_real.py
conda run -n EIT python export_csd_full_v3_examples.py
```

训练使用随机 \(64\times64\) real-only crop，但只在 14 像素安全边界内
计算损失；推理直接输入完整 SWT approximation，不再拼接 patch。基础
均值和尺度均为每个子带一个标量。冻结协议见
`csd_full_v3_protocol.json`，结果解释见 `CSD_FULL_V3_ANALYSIS.md`，
无字单图写入 `outputs/csd_full_v3_examples/`。

### CPG 与变分残差算子

确定性 CPG 基线在与 CRW 测试集零重叠的第二块确认集上运行：

```powershell
conda run -n EIT python run_cpg_v1_holdout.py
```

冻结主分数 \(T_{\mathrm{GMN}}\) 的主生成器宏 AUROC 为 0.6762，
95% CI 为 [0.6242, 0.7271]；9/9 个 leave-one-subband-out 结果高于
0.5。更简单的 \(T_{\mathrm{GM}}\) 达到 0.7161，说明 NLL 差没有带来
增益。

VI-0 和使用标准 ELBO、预测混合审计的 VI-0b 均只运行 real-only
门槛：

```powershell
conda run -n EIT python run_vi0_real_gate.py
conda run -n EIT python run_vi0b_real_gate.py
```

VI-0b 的后验是活跃且无模 4 伪影的，但条件先验相对标准残差模型的
NLL 改善 95% CI 为 [-0.0587, 0.1850]，未能证明额外条件预测能力。
因此没有拟合 VI 检测分数，也没有读取预留的第三块 fake 数据。完整
解释见 `VARIATIONAL_OPERATOR_ANALYSIS.md`。

### CPG 编解码与外部验证

GenImage 编解码历史匹配实验：

```powershell
conda run -n EIT python run_cpg_codec_v1.py
```

在为 fake 模拟配对真实图 JPEG 量化表、色度采样和块相位，并统一使用
Q75 重编码后，主宏 AUROC 仍为 0.6559，95% CI 为
[0.6105, 0.7005]。因此 GenImage 结果不能简单归因于
JPEG-real/PNG-fake 容器差异。

外部 LSUN-bedroom/ADM zero-shot 与重校准实验：

```powershell
conda run -n EIT python run_cpg_external_lsun_v1.py
```

编解码配对的外部 AUROC 仅为 0.5755，CI 跨 0.5。随后只用 LSUN
真实图重新训练 V3：

```powershell
conda run -n EIT python prepare_lsun_v3_splits.py
conda run -n EIT python run_csd_full_v3_real.py `
  --protocol csd_full_v3_lsun_protocol.json `
  --split-manifest outputs/csd_full_v3_lsun_real/split_manifest.json `
  --output outputs/csd_full_v3_lsun_real
conda run -n EIT python run_cpg_lsun_target_v1.py
```

LSUN V3 的真实图条件预测门槛全部通过，但独立 LSUN test 的历史匹配
CPG AUROC 仍只有 0.5378，95% CI 为 [0.4659, 0.6066]。因此 CPG
作为通用检测路线最终判定为 No-Go。完整证据链见
`CPG_VALIDATION_ANALYSIS.md`。

### SCPG-v4：1K 真实图 predictor

保持 full-map 网络结构与损失不变，将 real-only predictor 训练集从
128 张扩大到 1000 张：

```powershell
python prepare_csd_full_v4_imagenet_splits.py
python run_csd_full_v3_real.py `
  --protocol csd_full_v4_imagenet_1k_protocol.json `
  --split-manifest outputs/csd_full_v4_imagenet_1k/split_manifest.json `
  --output outputs/csd_full_v4_imagenet_1k
python run_scpg_v4_1k_genimage.py
python analyze_scpg_v4_paired.py
python analyze_scpg_v4_structure.py
python run_scpg_v4_genimage_confirmation.py
```

真实图条件均值增益由 0.5192 提升到 0.7574。固定 GenImage 开发
manifest 的全局 GMNQ Macro-AUROC 为 **0.8279**，相对旧全局模型的
配对提升为 +0.0739，95% CI 为 [+0.0375, +0.1092]。冻结模型在剩余
未使用 GenImage-Tiny val 图像上的确认结果为 **0.8166**，95% CI 为
[0.7612, 0.8694]。完整结果见 `SCPG_V4_1K_RESULTS.md`。

### Chameleon zero-shot

冻结 SCPG-v4 后，在 Chameleon 中预先抽取 256 张 real calibration，
以及互斥的 512 real + 512 fake zero-shot test：

```powershell
python prepare_scpg_v4_chameleon_manifest.py
python run_scpg_v4_chameleon_zero_shot.py
python analyze_scpg_v4_chameleon_shift.py
```

冻结 GMNQ 的 AUROC 为 **0.5369**，95% CI 为 [0.5020, 0.5716]；
无符号 \(T_{GM}\) 为 **0.5880**，95% CI 为 [0.5534, 0.6223]。
GMNQ 相对 \(T_{GM}\) 的配对差为 -0.0511，CI 全部低于零。18 个有符号
线性特征中有 8 个在外部域反向，说明 GenImage signed direction
不能直接迁移。完整负结果见 `CHAMELEON_ZERO_SHOT_ANALYSIS.md`。

### CRPT E0：固定阈值条件残差枢轴

针对 signed direction 在 Chameleon 上反向的问题，CRPT 不再用 fake
学习方向，而是对条件标准化残差的能量、跨子带协方差各向异性、有效秩
缺陷、空间非白性与残留低频依赖做双侧 real-only 枢轴化：

```powershell
python run_crpt_e0_real_gate.py
python prepare_crpt_e0_chameleon_manifest.py
python run_crpt_e0_external.py
python analyze_crpt_e0.py
```

真实图 gate 通过后，冻结阈值为 6.58194。全新且与父实验精确内容隔离的
Chameleon 1024 real + 1024 fake 上，CRPT AUROC 为 **0.6593**
（95% CI [0.6357, 0.6828]），相对冻结 \(T_{GM}\) 的配对增量为
+0.0528（95% CI [+0.0312, +0.0748]）。固定阈值 balanced accuracy
为 0.5850，但外部 real FPR 为 10.64%，因此尚不能声称来源无关的 5%
FPR。完整协议、推导和边界见 `crpt_e0_protocol.json` 与
`CRPT_E0_ANALYSIS.md`。

### CRPT D1–D2b：多来源枢轴与细粒度重建方向

D1 将 COCO-train real 加入固定枢轴参考，但在频率对齐的 DDA-COCO
上仍接近随机。D2 保留九个子带的99维残差结构，并使用按 COCO 内容
分组的固定 L2 logistic。扩大到512个配对训练身份后，D2b 在独立
DDA 内容上达到 **0.6070** Macro-AUROC，95% CI [0.5823, 0.6319]；
但 GenImage Macro 只有0.7045，新的 Chameleon 512+512 上仅0.5067。

因此 D2b 被定位为对齐 VAE 重建辅助分支，不能替代 E0 开放域算子。
完整正负结果和六生成器 GenImage 主表见 `CRPT_D1_D2_RESULTS.md`。

### CISE-P1：稳定条件创新与谱尾确认

CISE-P1 不再要求条件均值视觉上重建随机纹理，而是分析标准化创新场的
局部能量包络、跨子带协同与多滞后相关，并用三真实来源稳定性和六个
GenImage 训练生成器同向性固定选择 40 个条件特征。最终分数与解析谱尾
等权融合。

- GenImage Macro-AUROC：0.7715，最低生成器 0.6617
- 新 Chameleon 512+512：0.6283，95% CI [0.5940, 0.6619]
- 同图冻结 E0：0.6005；配对差 +0.0278，CI 跨零
- DDA Macro-AUROC：0.5462，继续作为对齐重建边界而非主目标
- 固定阈值新 Chameleon FPR：11.33%，阈值来源迁移仍未解决

完整方法、协议、正负结果和声明边界见 `CISE_P1_RESULTS.md`。

### CISE-P2/P3：条件化局部频谱创新

P2 将全局径向曲率、方向各向异性、局部 DCT 分布、高频有效自由度和
抗混叠响应组成五分支算子，但 GenImage、DDA 和旧 Chameleon 分别只有
0.7472、0.5340 和0.5692，按冻结协议判定为 No-Go。失败原因不是频谱
坐标不足，而是无条件频谱统计仍受图像内容和真实来源偏移主导。

P3 改为在 \(16\times16\) patch 上，用19维低频上下文预测5个高频分布
统计，再检测条件创新 \(H-\widehat\mu(L)\)。真实图前置门槛中，条件
均值相对无条件基线的 MSE 降低 **74.60%**，5/5目标均改善。固定17维
稳定投影与 P1 谱尾做 smooth-max 后：

- GenImage Macro-AUROC：**0.7839**，最低生成器0.6664
- 旧 Chameleon：0.6915
- 排除此前5,778张图的新 Chameleon 512+512：**0.6928**
  （95% CI [0.6598, 0.7249]）
- 固定阈值新 Chameleon FPR：9.38%，balanced accuracy：0.5938
- DDA Macro-AUROC：0.5251，仍是明确边界

同图确认中 P3 相对冻结谱尾提高0.0257，配对95% CI
[0.0033, 0.0494]。完整算子、P2负结果、P3确认和声明边界见
`CISE_P2_P3_RESULTS.md`。

### CISE-P4/P5：异方差与相位平均的负结果

P4 使用四个 patch 相位并由真实图模型同时预测条件均值与尺度。真实图
门槛全部通过：均值 MSE 改善74.71%，条件NLL改善124.68%，五个残差
二阶矩均在0.91–1.06；但冻结 P4 在 GenImage、DDA、旧 Chameleon 上
分别为0.7872、0.5272、0.6614，判定 No-Go。

事后2×2归因表明，除以条件尺度会提高GenImage却稳定损害Chameleon；
四相位均值在旧 Chameleon 达到0.7121。由此新冻结的P5在GenImage为
0.7879，但排除历史6,802张图后的第五块 Chameleon 确认只有
**0.6520**（CI [0.6183, 0.6849]），固定阈值FPR为17.77%，正式 FAIL。

冻结P3在第五块同图为0.6417；P3两块互斥样本合并AUROC为**0.6670**，
两块FPR分别9.38%和9.77%。因此P3仍是当前证据最完整的开放域算子，
但应表述为中等强度且存在块间波动，而不是稳定约0.69。完整证据见
`CISE_P4_P5_RESULTS.md`。

## 🎯 结论边界

当前最强证据支持“低频内容条件下的高频分布创新”具有可重复检测价值，
而不支持固定周期伪影或无条件频谱自由度是统一特征。P3 的成功仍不能
证明具体 U-Net 层或奈奎斯特因果链；要通过机制门槛，仍需完成配对的
标准/抗混叠 decoder 干预。DDA 的失败也说明完整生成与对齐 VAE 重建
需要不同机制专家，不能用单一 AUROC 掩盖边界。
