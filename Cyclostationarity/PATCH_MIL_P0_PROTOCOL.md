# PATCH-MIL P0 v0.1 ResNet50 锁定候选（top-k tie 审查中）

> 当前尚未最终锁定：`w=0` 时 196 个 patch logit 完全并列，普通 stable top-k 会把首步梯度只分给 row-major 前 20 个位置。该子梯度定义必须在任何图片读取或 forward 前完成独立审查。

## 1. 科学定位

PATCH-MIL P0 是使用 GenImage 真假标签的**监督性能轨**，不是 Real-Only、不是一类 OOD 检测，也不是确认性实验。唯一数据块是历史开发表 `outputs/cise_p3_dev/genimage_development_scores.csv` 预注册出的 240 张图片；因此即使通过，结论也只能是“开发候选”。

Chameleon 是永久硬拒绝域。清单、路径、输出目录或任何运行时输入中只要出现大小写无关的 `chameleon` 字符串，必须在 `stat`、打开、哈希或解码对应文件之前终止。Chameleon 的图像、标签、阈值和历史分数均不得参与本阶段。

## 2. 固定 manifest

- seed：`2026073104`。
- 父表 SHA-256：`c8c0acf0c80c8bcd2e38c6d0ad66ee03e1acd6352eed322c3b5dfd77830ee47a`。
- 对父表中的原样路径 $p$ 计算

  $$
  h(p)=\operatorname{SHA256}\!\left(\operatorname{UTF8}(\texttt{"2026073104|"}+p)\right),
  $$

  再按 `(h(p), p)` 升序排序。选择不能使用 P3、标签之外的元数据或图片内容。
- generator 顺序：`adm, glide, midjourney, sdv5, vqdm, wukong`。
- 每个 generator 取 20 fake，共 120 fake。
- 128 real 全局排序取前 120，再连续切成 6 个 20-row pseudo group，与上述 generator 一一配对。
- manifest 固定为 240 个大小写无关的唯一路径和 240 个大小写无关的唯一 `content_id`，从而禁止跨 LOGO group 的内容复用；全部 `source=genimage`、`role=development_test`。每组 20 real + 20 fake；`S_P3` 只是同图基线，高分方向固定为 fake。
- manifest SHA-256：`fa6d57f71be566736cccfaf313ac943eff1e07e120976be15bbaa79d7d419d35`。

已知 provenance confound 必须显式报告：120 real 全为 `.JPEG/nature`，120 fake 全为 `.png/ai`，扩展名和目录角色都可完美预测标签。路径、扩展名和目录 token 永远不得进入模型。图片实际执行时对**用于解码的同一份源字节**计算 SHA-256，并在任何 head fit 前要求 240 个内容哈希全局唯一；这防止不同路径或 group 指向复制内容，但不把哈希作为特征。

120 real 的 basename 还必须全部满足 `ILSVRC2012_val_*.JPEG`。公开 ResNet50 权重声明在 ImageNet train 上预训练；按标准 train/val split，本实验不声称存在 exact overlap，但无法只从本地权重证明训练成员关系。1000-logit semantic 负控把 class/domain familiarity 作为阻塞风险检查，却不能被解释为证明“无预训练重叠”。该限制必须保留在所有结论中。

## 3. 唯一激活 backbone

结果前资源决策已经冻结为：

```text
timm/resnet50.a1_in1k (standard full model)
one layer3 forward hook / reduction=16
patch output = 1024 x 14 x 14
same-forward semantic output = 1000 ImageNet logits
```

本机权重文件为
`C:/Users/czh/.cache/huggingface/hub/models--timm--resnet50.a1_in1k/snapshots/767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors`，固定 SHA-256 为
`773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb`。

backbone 全参数冻结并保持 evaluation 模式。每图只做一次 full-model forward，同时用唯一 layer3 hook 取得 feature map，并取得最终 1000-way ImageNet logits 作为不进入主 head 的语义负控。layer3 按 row-major 空间顺序变为 196 个 1024D patch feature；不做 patch L2 normalization、额外 projection、微调或多层融合。

DINOv2 已彻底非激活，不是备选模型。无论 P0 成功或失败，都禁止切换到 DINO、其他 ResNet 层或更大 backbone 后继续报告同一 P0。

## 4. 运行环境与确定性

唯一允许环境：

```text
Python environment: EIT
torch: 2.7.0+cu126
timm: 1.0.21
Pillow: 11.2.1
scikit-learn: 1.6.1
CUDA runtime: 12.6
cuDNN: 90701
device: cuda:0
CUBLAS_WORKSPACE_CONFIG: :4096:8
```

`CUBLAS_WORKSPACE_CONFIG=:4096:8` 必须在 import torch、首次 CUDA context 或 cuBLAS matmul 之前设置。运行时必须核验以上版本，固定 NumPy/PyTorch/CUDA seed 为 `2026073104`，启用 deterministic algorithms，关闭 cuDNN benchmark 和 CUDA/cuDNN TF32。特征提取 batch size 固定为 16，输出保存为 float32。

## 5. 唯一图像变换

每张图片只允许以下流水线：

1. Pillow 解码并 `convert("RGB")`。
2. 令 $s=\min(H,W)$；以 `floor((W-s)/2), floor((H-s)/2)` 为左上角做中心正方形裁剪。
3. Pillow `BICUBIC` 缩放为 259×259；该尺寸故意不与 8 像素网格对齐。
4. 固定裁剪 `[17:241,17:241]` 得 224×224。
5. 只做一次内存 JPEG 往返：`quality=75, subsampling=2, optimize=False, progressive=False`，然后从该字节流解码并转 RGB。
6. 转 `[0,1]` float32，按 ImageNet mean `(0.485,0.456,0.406)`、std `(0.229,0.224,0.225)` 归一化。

禁止随机 crop、flip、颜色增强、多尺度、多 JPEG view 或源文件元数据特征。

## 6. Linear patch head 与唯一聚合

对冻结特征 $f_{ij}\in\mathbb R^{1024}$：

$$
\ell_{ij}=w^\top f_{ij}+b.
$$

每图唯一分数是最高 10% patch logits 的均值：

$$
S_i=\frac1{20}\sum_{j\in\operatorname{TopK}(\ell_i,20)}\ell_{ij},
\qquad 20=\left\lceil0.1\times196\right\rceil.
$$

前向值严格等于普通 top-k mean。为避免 $w=0$ 时任意选择 row-major 前 20 个 patch，边界并列的子梯度固定为对称均分：令 $\tau$ 为第 20 大值，$A=\{\ell>\tau\}$、$T=\{\ell=\tau\}$；$A$ 中每项梯度为 $1/20$，$T$ 中每项梯度为 $(20-|A|)/(20|T|)$。因此全零 logits 时 196 个位置的梯度均为 $1/196$，且算子对空间排列等变。禁止随机扰动、按 row-major 选并列、max/mean 混合、改变 top-k 或 attention pooling。

## 7. 六折 LOGO 与训练目标

第 $g$ 折同时排除 generator $g$ 的 20 fake 及其配对的 20 real；剩余五组训练。每个训练组使用全部 $20\times20$ 组内配对：

$$
L_q(w,b)=\frac1{400}\sum_{i\in F_q}\sum_{j\in R_q}
\operatorname{softplus}\!\left[-(S_i-S_j)\right],
$$

$$
L(w,b)=\max_{q\ne g}L_q(w,b)+10^{-3}\lVert w\rVert_2^2.
$$

固定 full-batch `torch.optim.Adam`：$w=0$ 初始化；$b\equiv0$ 是常数，不作为 Parameter 或 optimizer state。learning rate `1e-2`、`betas=(0.9,0.999)`、`eps=1e-8`、300 steps；无 scheduler、early stopping、AdamW 或调参。L2 只作用于 $w$。

硬 max 固定实现为无 `dim` 参数的 `torch.stack(group_losses).max()`。在第 0 step，$w=0,b\equiv0$ 导致五组损失都应严格等于 $\log2$。runner 必须在任何更新前记录每组值和极差，并验证：

- 五组极差不超过 `1e-12`；
- scalar `torch.max()` 在五个严格并列最大值间给每组 $1/5$ backward 梯度；
- 第一次 backward 后 $|\nabla_b|\le10^{-12}$。

配对差中公共偏置 $b$ 恒等抵消，所以它不是有效自由度，固定为常数 0。独立 probe 仍核验其理论梯度为 0。审计失败立即停止。

每行只保留 held-out 折 OOF 分数。每 generator AUROC 使用该组 20 fake 与 20 real；Macro-AUROC 为六组算术平均。P3 在完全相同的行和分组上计算。

## 8. 固定统计审计

### 8.1 配对、generator 分层 bootstrap

使用 seed `2026073104` 做 2,000 次 bootstrap。每个 generator stratum 内分别有放回抽样 20 fake 和对应的 20 real；PATCH-MIL 与 P3 复用相同 index。统计量为六 generator Macro-AUROC 差

$$
\Delta=\operatorname{MacroAUC}_{\rm PATCH}-\operatorname{MacroAUC}_{\rm P3}.
$$

区间固定为 NumPy `method="linear"` 的 2.5% 和 97.5% 分位数。

### 8.2 Label permutation

固定 20 次。第 $r$ 次使用 `numpy.random.default_rng(2026073104+r)`，按固定 generator 顺序，在每个 40-row group 内置换原 20/20 标签，仍保持 20 assigned-fake 与 20 assigned-real。完整重跑六折 head 训练，但 held-out AUC 始终对原始真标签计算；报告 20 个 Macro-AUROC 的均值。

### 8.3 JPEG/颜色捷径审计

只从第 5 步最终内存 JPEG 记录七维量：JPEG byte length、解码后 `[0,1]` RGB 三通道均值、三通道 population variance (`ddof=0`)。禁止原文件大小、EXIF、文件名和路径 token。

每折仅用训练行均值/标准差标准化（std floor `1e-12`），固定
`LogisticRegression(penalty="l2", C=1, solver="lbfgs", max_iter=1000, random_state=2026073104+fold_index)`，在 held-out 组计算 AUROC并取六折宏平均。

### 8.4 扩展 codec/resampling 负控

扩展负控共 41 维，并且**不得输入主 Patch 或 GAP head**。它包含原 7D，以及最终 JPEG 解码图的固定 $Y=0.299R+0.587G+0.114B$ 统计：水平差分、垂直差分、四邻域 Laplacian、3×3 binomial high-pass 各自的 mean-absolute/RMS/absolute-q90；相邻差分在水平与垂直各 8 个网格相位的 log energy ratio；Hann window FFT 在固定径向边界 `[0,.1,.2,.3,.4,.5,.71]` 的 6 个 log mean-power。使用与 7D 完全相同的 train-fold-only 标准化与固定 L2 logistic。

### 8.5 语义与 GAP 定位负控

同一次 ResNet forward 的 1000-way ImageNet logits 只进入 train-fold-only 标准化的固定 L2 logistic，作为语义混杂负控，不进入主 head。另在同一 layer3 特征上训练完全相同的 rank/GroupDRO linear head，但唯一聚合固定为全部 196 patch mean（GAP）。实现可预先对 196 个冻结特征取均值并作为一个 patch 训练；这与每步平均 196 个线性 logits 代数等价。它回答 Top-20 局部定位是否真正优于全局语义/构图统计。

所有负控同时报告 raw per-generator/macro AUROC 和
$\operatorname{AUC}_{2s}=\max(\operatorname{AUC},1-\operatorname{AUC})$；阻塞判定使用 two-sided 值，从而 raw AUC 很低时不能通过方向翻转逃避混杂结论。

## 9. Go/No-Go

P0 Go 必须同时满足：

1. $\operatorname{MacroAUC}_{\rm PATCH}-\operatorname{MacroAUC}_{\rm P3}\ge0.02$；
2. 2,000 次配对 bootstrap 的 $\Delta$ 95% CI 下界严格大于 0；
3. 六个 generator 的 PATCH-MIL AUROC 均严格大于 0.60；
4. PATCH 相对 GAP 的 Macro-AUROC 增益至少 0.02，且相同配对 bootstrap 的 95% CI 下界严格大于 0；
5. 原 7D metadata logistic 的 two-sided LOGO Macro-AUROC 不高于 0.60；
6. 扩展 codec 与 1000-logit semantic logistic 各自的 two-sided Macro-AUROC 不高于 0.60，且每 generator two-sided AUROC 不高于 0.70；
7. 20 次 label-permutation Macro-AUROC 均值位于闭区间 `[0.45,0.55]`。

为控制时间，先执行除 permutation 外的全部主结果、P3、GAP、codec/semantic controls 与 bootstrap。任一不可逆前置门失败时，立即记为 No-Go，并把 permutation 明确记作 `not_run_due_to_irreversible_prior_gate_failure`；不得声称 permutation 通过。只有其他门全部通过才运行 20×6 次置换。这不改变 Go 的必要条件。

任一失败即停止：不与 P3 融合、不换 backbone/layer、不改变聚合、不增加增强，也不读取 Chameleon 做解释。全部通过仍只是开发候选，需另注册未见数据确认。

## 10. 防漂移锁

runner 在任何 manifest 图片的 `stat/open/hash/decode` 或任何 backbone forward 之前，必须依次核验：

- 外部 lock 自身的 canonical SHA-256；
- 协议 canonical self-hash 和协议文件 byte SHA-256；
- manifest byte SHA-256、240 行结构、固定分组与 Chameleon 硬拒绝；
- ResNet 权重 byte SHA-256；
- runner 实现 byte SHA-256；
- 环境版本和全部冻结语义。

任何漂移必须在图片访问前失败。实际执行还需显式命令行授权开关；缺少该开关时只能完成无图片 preflight。正式锁和实现将在独立审查通过后才获准启动图片读取与 forward。
