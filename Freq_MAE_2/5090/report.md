# Freq_MAE_2 实验报告

**阶段**：探索期  
**口径**：导师汇报版（当前代码状态优先）  
**模型**：FreqMAE（高频 Gaussian NLL）+ 跨 mask 一致性探索 + GMM 联合评分  
**数据集**：GenImage-Tiny 验证集（7 类生成器）+ COCO / DIV2K / Flickr2K / GenImage-nature 真实图训练与校准  
**说明**：本页前半部分是更新版汇报；后半部分保留旧版详细记录，其中部分 `COMB` 定义和结果已经过时。

---

## 0. 先给导师的三句话结论

- **[核心目标]** 我们想把 `Freq_MAE` 从“单次重建误差检测”推进到“高频关系结构检测”。
- **[当前判断]** `NLL` 对 GAN 类生成器仍然有效，但对扩散类生成器不稳；`CONS` 是合理探索，但目前没有解决扩散检测这个核心瓶颈。
- **[代码现状]** 代码层面已经补齐了 `sigma` 正则、`GMM` 联合评分、`ACC`、epoch-tagged 校准缓存、线程稳定性修复；但仓库里**没有一套与最新代码完全对应的新结果文件**，所以必须区分“已实现”和“已验证”。

## 1. 我们到底在解决什么问题

基线 `Freq_MAE` 的基本思路是：

- **[分解]** 先把图像分成低频 `L` 和高频 `H`
- **[建模]** 让 MAE 在给定 `L` 和部分可见 `H` 的条件下预测被遮蔽的 `H`
- **[检测]** 用 masked patch 上的 Gaussian `NLL` 作为异常分数

它本质上回答的是一个问题：

> 在给定低频语义和局部上下文后，这块高频内容有多意外？

这个问题对 GAN 类图像常常够用，因为 GAN 高频往往偏平、偏假，和真实图高频统计差异较大。
但对扩散模型，问题就来了：

- **[困难点]** 扩散图像的高频幅度统计已经很接近真实图
- **[后果]** 单看一次条件重建误差，真实图和扩散图可能非常接近
- **[研究动机]** 所以我们开始尝试：除了“单点误差”，能不能再测“跨 patch 的关系是否自洽”

这就是 `Freq_MAE_2` 的出发点。

## 2. 当前系统的完整做法

### 2.1 数据与训练设置

- **[训练真实图]** `COCO train2017`、`Flickr2K_HR`、`DIV2K_train_HR`、`DIV2K_valid_HR`，以及 7 个生成器目录下的 `train/nature`
- **[校准真实图]** `COCO train/val`、`DIV2K train/valid`、7 个生成器目录下的 `train/nature`
- **[验证集]** 每个生成器各自的 `val/nature` 对 `val/ai`
- **[图像参数]** `256x256`，`patch_size=16`，共 `256` 个 patch
- **[频率分解]** `BLUR_SIGMA=2.0`，`BLUR_KERNEL=13`
- **[训练超参]** `batch=256`，`epochs=200`，`AdamW(lr=1e-4, wd=1e-4)`，`grad_clip=1.0`

### 2.2 模型结构

- **[Encoder 输入]** 只看完整的低频 `L_patches`
- **[Decoder 输入]** `Encoder` 输出 + 可见高频 patch 投影 + 被遮蔽位置的可学习 `mask_token`
- **[输出]** 每个 patch 预测 `(mu, log_sigma)`
- **[训练损失]** 只在 masked patch 上计算 Gaussian `NLL`

也就是说，模型不是在做像素级复原，而是在学一个条件分布：

> `p(H_masked | L_all, H_visible)`

### 2.3 `sigma` 的作用与新增正则

`log_sigma` 允许模型表达“不确定性”：

- **[好处]** 难预测区域可以容许更大的方差，避免把所有 patch 一视同仁
- **[风险]** 模型也可能偷懒，直接把 `sigma` 放大来压低损失

所以训练里新增了：

```python
sigma_reg = log_sigma[mask].mean()
loss = nll_loss + cfg.LAMBDA_SIGMA * sigma_reg
```

当前 `LAMBDA_SIGMA=0.01`。这不是为了让 `sigma` 越小越好，而是防止它无约束膨胀。

## 3. 三个检测信号各自在测什么

### 3.1 `NLL`

- **[本质]** 单次条件预测误差
- **[擅长]** 抓“这块高频本身不像真实图”的样本
- **[短板]** 对扩散图，若它已经很接近真实图先验，`NLL` 未必能拉开

### 3.2 `CONS`

`CONS` 不是再算一遍 `NLL`，而是在测一个更强的问题：

> 这张图在模型的“交替补全”过程中，是否是一个稳定的自洽点？

具体来说：

- **[第一步]** 用真实的另一半高频作上下文，得到 `mu_A^real`、`mu_B^real`
- **[第二步]** 再把模型自己预测出的另一半高频注回去，得到 `mu_A^virtual`、`mu_B^virtual`
- **[第三步]** 比较同一目标在“真实上下文”和“虚拟上下文”下的 `NLL` 差值 `Δ`

如果一张图真的是模型认知里的稳定结构，那么把真实上下文换成模型自己补出来的上下文后，预测不该明显漂移；如果会漂移，说明这张图的跨块关系不稳定。

这个动机是合理的，但当前实验表明：**它对 GAN 有一定补充，对扩散并没有打到要害。**

### 3.3 `COMB`

这里旧报告已经过时。当前代码里的 `COMB` 不再是简单的 `|z_NLL| + |z_CONS|`，而是：

- **[做法]** 用校准集上的 `(NLL, CONS)` 拟合 `GaussianMixture`
- **[当前设置]** `GMM_K=1`
- **[含义]** `K=1` 时本质上就是单高斯联合密度 / Mahalanobis 视角
- **[动机]** 不再假设 `NLL` 与 `CONS` 独立，而是显式建模它们的相关性

这一步是方法上更正确的更新，但**目前仓库里没有与这版 `GMM-COMB` 严格对应的新完整结果表**。

## 4. 实验是怎么一步步演化到现在的

- **[阶段 A：基线搭建]** 先搭好 `FreqMAE`，用 masked high-frequency Gaussian `NLL` 做检测
- **[阶段 B：加入 `H_override`]** 在 `model.py` 里加入可选的虚拟高频上下文注入，只在评估时用，不改训练目标
- **[阶段 C：提出 `CONS`]** 设计互补 mask + 四次前向的交替补全一致性评分
- **[阶段 D：发现校准问题]** 早期模型 `CONS std≈0`，以及旧缓存复用导致 stale cache，很多数字其实不可信
- **[阶段 E：修复评估管线]** 加入按 epoch 命名的校准缓存、`std floor`、`ACC` 输出
- **[阶段 F：改进联合评分]** 把旧版 `COMB` 改成 `GMM` 联合负对数似然
- **[阶段 G：提高训练稳定性]** 在训练里加入 `sigma` 正则，并打印 `sigma` 统计；在评估里限制 `OMP/OPENBLAS/MKL` 线程，避免 `GMM` 阶段崩溃

换句话说，当前项目最大的进展不只是多了一个信号，而是**训练-校准-评估这一整条链条被修得更可信了**。

## 5. 目前哪些结论是真的，哪些还不能下结论

### 5.1 已验证的历史结论

根据仓库中已有的历史结果，可以比较稳地说：

- **[结论 1]** `NLL` 对 `biggan`、`glide` 这类生成器确实有效
- **[结论 2]** `CONS` 对部分 GAN 有边际补充，但幅度不大
- **[结论 3]** `CONS` 对 `adm/sdv5/wukong` 这类扩散模型没有稳定收益，甚至可能反向
- **[结论 4]** 旧版 `COMB` 没有体现出稳定优于 `NLL` 的结果

### 5.2 不能直接下结论的部分

- **[未验证 1]** 现在这版 `GMM-COMB` 是否真的优于旧版 `|z|` 相加
- **[未验证 2]** `sigma` 正则对最终检测性能到底改善了多少
- **[未验证 3]** 新增 `ACC` 指标在当前最佳 checkpoint 上的实际水平

原因很简单：这些改动都已经写进代码，但还没有一套同步归档的新完整实验结果留在仓库里。

## 6. 我对当前结果的判断

- **[判断 1]** `Freq_MAE_2` 最有价值的地方，不是已经拿到了更高 SOTA，而是把问题从“高频幅度异常”推进到了“高频关系异常”
- **[判断 2]** `CONS` 是一个合格的研究假设，但目前证据显示它更像是 `NLL` 的补充项，而不是新的主力信号
- **[判断 3]** 扩散检测难，不是因为我们训练得不够久这么简单，而是因为扩散图已经被优化得非常接近真实图的局部先验
- **[判断 4]** 如果继续只围绕一阶误差或一步自洽性打转，收益可能有限

我现在更倾向于把 `CONS` 定位为：

> 一个帮助我们理解“模型是否学到了跨 patch 高频关系”的诊断工具，
> 而不是最终解决扩散检测的核心武器。

## 7. 为什么我现在更看好“残差各向异性”

当前 `NLL` 和 `CONS` 的共同问题是：

- **[共同点]** 它们都还在问“局部拟合得是否像真实图”
- **[问题]** 扩散模型正是最擅长把这些局部统计做得像真实图的

所以我现在更看好一个新的角度：

- **[候选]** 看预测残差场有没有自然图像那种主方向 / 各向异性结构
- **[直觉]** 真实图纹理与边缘有方向性；扩散生成更容易把残差做得更平均、更各向同性
- **[优点]** 这个信号不需要改训练，可以直接在当前模型上评估

这也是我当前认为**性价比最高**的下一步。

## 8. 如果我是学生，现在会怎么向导师提建议

- **[建议 1]** 先不要急着把高频送进 encoder 做大改架构
- **[理由]** 这会导致权重不兼容、`CONS` 评估成本再上升，而且收益并不确定
- **[建议 2]** 先把新评估链条跑完整：`NLL + CONS + GMM-COMB + ACC`
- **[建议 3]** 然后优先实现并验证“残差各向异性”
- **[建议 4]** 如果扩散瓶颈依然没有打开，再开新实验分支做“visible H 进入 encoder”的架构版本

我真正想请导师拍板的是两件事：

- **[问题 A]** 接下来资源优先投在“新信号”还是“新架构”
- **[问题 B]** `CONS` 应该继续作为主线深入，还是收敛成一个辅助诊断分数

## 9. 本页后半部分怎么阅读

- **[前半部分]** 以上内容是当前汇报口径，以现有代码为准
- **[后半部分]** 下面保留旧版详细记录，方便追溯历史实验数字
- **[注意]** 旧版里关于 `COMB` 的定义、部分阶段性结论和“当前状态”描述已经不是最新口径

---

## 一、研究背景与动机

### 1.1 基线工作（Freq_MAE）

Freq_MAE 的检测逻辑：将图像做高斯模糊分离低频 L 和高频 H，用 MAE 只在高频域做重建，以重建的负对数似然（NLL）作为异常分数。直觉是：

- **GAN 图**：高频成分被过度平滑，模型以异常低的 NLL 预测它 → NLL 偏低  
- **扩散图**：高频有异常结构，NLL 偏高  

这本质是一个**边缘条件概率**检验：给定低频 L，被遮蔽高频 H 有多意外。

### 1.2 已有文献的限制

文献中"Detecting AI-Generated Images via Contextual Anomaly Estimation in Masked AutoEncoders"已在做类似的事：以 MAE 重建误差作为上下文异常分数。单纯的 NLL 方案在学术贡献层面较为有限。

### 1.3 新出发点

我们需要更深层的信号。传统 NLL 回答的是：

> "这个 patch 的高频内容有多意外？"（一阶条件边缘概率）

更有价值的问题是：

> "可见部分和掩码部分的**统计关联结构**是否符合真实图像的规律？"（二阶联合结构）

这是本项目的核心出发点。

---

## 二、模型架构（FreqMAE）

架构与 Freq_MAE 保持一致，新增 `H_override` 接口用于评估阶段注入虚拟上下文。

### 2.1 频率分离

```
L = GaussianBlur(x, sigma=2.0, kernel=13)
H = x - L
```

L 为低频，包含语义结构；H 为高频，包含纹理细节。检测信号完全来自 H。

### 2.2 整体流程

```
Encoder:  L_patches (全部 256 个) → Transformer → enc_tokens
Decoder:  enc_tokens (投影) + H_patch_proj(H_visible | mask_token) → 预测 H_masked
Loss:     Gaussian NLL 仅在被 mask 的 H patches 上计算
          NLL = 0.5 * ((H_gt - mu) / sigma)^2 + log(sigma)
```

关键设计点：

- Encoder **永远看全部 L patches**，不做 L 的 masking，只在 H 上做 masking
- Decoder 通过注入可见 H patches 作为高频上下文，配合 mask token 预测缺失 H
- 输出为 (mu, log_sigma)，建模 Gaussian 条件分布，允许模型表达不确定性

### 2.3 架构参数

| 模块 | 参数 |
|---|---|
| 图像大小 / patch 大小 | 256 × 256 / 16 × 16，共 256 patches |
| patch 维度 | 16 × 16 × 3 = 768 |
| Encoder dim / depth / heads | 512 / 6 / 8 |
| Decoder dim / depth / heads | 256 / 4 / 8 |
| 训练 mask ratio | 75% |
| Batch size | 256（RTX 5090） |
| 优化器 | AdamW，lr=1e-4，cosine decay × 200 epochs |

### 2.4 新增接口：H_override

为支持一致性评估，`forward()` 新增可选参数：

```python
def forward(self, x, mask_ratio=0.75, mask=None, H_override=None):
    ...
    H_context = H_override if H_override is not None else H_patches
    H_proj    = self.H_patch_proj(H_context)
    H_input   = torch.where(mask_exp, mask_token, H_proj)
    dec       = dec + H_input
```

`H_override` 不影响 masked 位置（masked 位置始终使用 mask_token），只替换可见位置的高频上下文。训练时不使用此参数，架构本身无需任何改动。

---

## 三、核心创新：跨 mask 一致性信号（CONS）

### 3.1 理论动机

真实图像存在一个关键统计性质：**可见 H patches 对掩码 H patches 的预测具有一致性**。

直观理解：对一张真实图，不管从哪半部分去预测另一半，模型的预测先验（真实图先验）和图像本身匹配 → 替换上下文影响不大。

对 AI 图：模型的真实图先验和 AI 图的实际内容存在系统性偏差 → 替换上下文影响明显。

### 3.2 算法

对每张图执行 `N_CONSISTENCY_PAIRS`（默认 4）对互补 mask，每对 4 次 forward pass：

```
Step 1: 生成互补 mask
  mask_A：随机选取 N/2 个 patch 位置（50%）
  mask_B：mask_A 的补集（另外 50%）

Step 2: 真实上下文前向
  Pass 1: mask=A，可见=真实 H_B → 模型预测 A → μ_A^real, σ_A^real
  Pass 2: mask=B，可见=真实 H_A → 模型预测 B → μ_B^real, σ_B^real

Step 3: 虚拟上下文前向（H_override）
  Pass 3: mask=A，H_override=μ_B^real → 预测 A → μ_A^virtual, σ_A^virtual
  Pass 4: mask=B，H_override=μ_A^real → 预测 B → μ_B^virtual, σ_B^virtual

Step 4: 计算一致性分数 Δ（per image）
  Δ = [NLL(H_A | μ_A^virtual) - NLL(H_A | μ_A^real)]
    + [NLL(H_B | μ_B^virtual) - NLL(H_B | μ_B^real)]
```

最终 CONS 分数为 4 对的 Δ 均值。

### 3.3 信号解读

| 情况 | Δ 大小 | 原因 |
|---|---|---|
| 真实图 | Δ ≈ 0 | 模型先验与图像一致，用预测替换真实上下文几乎无影响 |
| GAN 图 | Δ 大 | GAN H 过于平滑，模型的自然纹理先验和实际 GAN 内容不同，替换上下文后预测改变 |
| 扩散图（预期） | Δ 大 | 扩散 H 和真实图先验有系统偏差 |

### 3.4 计算代价

每张图的 forward pass 次数对比：

| 方法 | forward 次数 |
|---|---|
| NLL（8 次 mask） | 8 次 |
| CONS（4 对互补 mask） | 4 × 4 = 16 次 |
| NLL + CONS 联合 | ~24 次（分开计算） |

在 RTX 5090 上，评估全量（7 类生成器 + 校准集）约需 1.5~2 小时。

---

## 四、评估设计（历史结果与当前代码口径需分开看）

### 4.1 当前代码口径 vs 历史结果口径

| 项目 | 当前代码 | 历史表格 |
|---|---|---|
| NLL | K 次随机 mask 的均值 NLL，双侧 `|z|` 阈值 | 一致 |
| CONS | `Δ` 均值，双侧 `|z|` 阈值 | 一致 |
| COMB | `GMM` 对 `(NLL, CONS)` 联合建模后的负对数似然 | 旧版 `|z_NLL| + |z_CONS|` |
| ACC | 当前 `evaluate.py` 会对 `NLL / CONS / COMB` 都输出 `ACC` | 历史表格未完整记录 |

### 4.2 z 归一化与当前 GMM 联合评分

```
z_NLL(x)  = |NLL(x)  - calib_mu_NLL|  / calib_std_NLL
z_CONS(x) = |CONS(x) - calib_mu_CONS| / calib_std_CONS
```

校准集：COCO train/val + DIV2K + GenImage train/nature（全真实图，共约 2.5 万张）。

当前代码中：

- **[NLL / CONS]** 仍采用上面的 `z` 归一化与双侧阈值
- **[COMB]** 不再使用独立 `z` 相加，而是直接对原始 `(NLL, CONS)` 特征拟合 `GaussianMixture`
- **[当前超参]** `GMM_K=1`，等价于单高斯联合密度 / Mahalanobis 视角

### 4.3 校准缓存策略

校准分数缓存文件按 epoch 命名（`calib_nll_ep{N}.npy`、`calib_cons_ep{N}.npy`），避免跨 checkpoint 复用，防止 stale cache 污染。加入 std floor（`max(std, 1e-6)`）防止 epoch 早期 std≈0 时的除零错误。

### 4.4 当前评估脚本新增但尚未形成新结果归档的部分

- **[线程稳定性]** 在 `evaluate.py` 顶部限制 `OMP/OPENBLAS/MKL` 线程数，避免 `GMM` 阶段崩溃
- **[ACC]** 当前脚本会输出并保存三路信号的 `ACC`
- **[重要提醒]** 下文历史结果表格主要对应旧版 `COMB`，不能直接拿来证明当前 `GMM-COMB` 有效

---

## 五、历史实验结果（旧版 COMB 口径）

共进行三次正式评估，checkpoint 来自同一训练任务（目标 200 epochs）的不同阶段。

这里必须强调：

- **[可信的历史信息]** `NLL`、`CONS` 的趋势与结论仍可参考
- **[已过时的部分]** 下列表格中的 `COMB` 是旧版 `|z_NLL| + |z_CONS|`
- **[缺失的部分]** 当前代码已经支持 `GMM-COMB` 与 `ACC`，但仓库里没有对应的新完整结果文件

---

### 5.1 Run 1 — Epoch 1（校准 std≈0，结果存疑）

**Checkpoint**：epoch=1，train NLL=-0.84977  
**校准**：NLL mean=-1.4285, std=0.3036；**CONS mean=0.0000, std=0.0000**  
**问题**：epoch 1 时 `H_patch_proj` 权重尚未激活，模型不使用 H 上下文 → 所有图 Δ≈0，CONS std≈0。z 归一化分母趋零，CONS 数值由数值噪声放大决定，不可信。

| Generator | NLL AUROC / AUPR | CONS AUROC / AUPR | COMB AUROC / AUPR |
|---|---|---|---|
| biggan | 0.769 / 0.654 | 0.571 / 0.544 | 0.709 / 0.612 |
| vqdm | 0.569 / 0.535 | 0.569 / 0.571 | 0.593 / 0.565 |
| sdv5 | 0.526 / 0.560 | 0.512 / 0.543 | 0.515 / 0.557 |
| wukong | 0.551 / 0.620 | 0.552 / 0.592 | 0.544 / 0.608 |
| adm | 0.418 / 0.423 | **0.763 / 0.733** | 0.681 / 0.629 |
| glide | 0.716 / 0.613 | 0.554 / 0.537 | 0.684 / 0.599 |
| midjourney | 0.517 / 0.490 | 0.527 / 0.509 | 0.528 / 0.507 |
| **平均** | 0.5808 / 0.5565 | 0.5783 / 0.5756 | 0.6075 / 0.5824 |

adm 的 CONS AUROC=0.763 是假阳性，由 std≈0 数值放大导致，不作为有效结论。  
此次 CONS 校准缓存（calib_cons.npy，未含 epoch 标记）被下一次运行误用，引发 Run 2 的严重问题。

---

### 5.2 Run 2 — Epoch 23（stale cache，CONS 完全失效）

**Checkpoint**：epoch=23，train NLL=-2.08349  
**校准**：加载了 Run 1 的旧缓存（无 epoch 标记），CONS mean=0.0000, std=0.0000  
**问题**：epoch 23 的 CONS 测试分数非零，用 std=0 归一化 → z=inf 或 NaN，AUROC 计算混乱。NLL 部分正常，CONS/COMB 数据无效。

| Generator | NLL AUROC / AUPR | CONS AUROC / AUPR | COMB AUROC / AUPR |
|---|---|---|---|
| biggan | **0.808 / 0.789** | 0.147 / 0.334 ← 异常 | 0.147 / 0.334 |
| vqdm | 0.641 / 0.650 | 0.490 / 0.512 | 0.490 / 0.512 |
| sdv5 | 0.495 / 0.493 | 0.441 / 0.448 | 0.441 / 0.448 |
| wukong | 0.424 / 0.445 | 0.473 / 0.480 | 0.473 / 0.480 |
| adm | 0.574 / 0.543 | 0.582 / 0.547 | 0.582 / 0.547 |
| glide | **0.860 / 0.845** | 0.148 / 0.334 ← 异常 | 0.149 / 0.334 |
| midjourney | 0.711 / 0.712 | 0.281 / 0.370 | 0.282 / 0.370 |
| **平均** | **0.6447** / 0.6393 | 0.3660 / 0.4320 | 0.3661 / 0.4321 |

NLL 在 epoch 23 明显提升（平均 0.6447），说明模型持续收益于训练。  
CONS/COMB 因 stale cache 完全失效，数据废弃。  
此次发现了 **stale cache 效应**：NLL AUROC 相对 Run 1 稳步提升，见第七章分析。  
**修复**：校准缓存改为 epoch-tagged 命名（`calib_nll_ep{N}.npy`），保证每次使用匹配 checkpoint 的校准。

---

### 5.3 Run 3 — Epoch 31（正确校准，全部信号可信）

**Checkpoint**：epoch=31，train NLL=-2.12280  
**校准**：NLL mean=-2.0747, std=0.5547；CONS mean=0.2546, std=1.0031  
**状态**：epoch-tagged 缓存，std > 0，因此 `NLL / CONS` 可信；其中 `COMB` 仍是旧版 `|z|` 相加口径。

| Generator | NLL AUROC / AUPR | CONS AUROC / AUPR | COMB AUROC / AUPR |
|---|---|---|---|
| biggan | 0.665 / 0.698 | **0.687** / 0.553 | 0.673 / 0.661 |
| vqdm | 0.591 / 0.611 | 0.532 / 0.532 | 0.597 / 0.599 |
| sdv5 | 0.529 / 0.522 | 0.483 / 0.471 | 0.515 / 0.498 |
| wukong | 0.538 / 0.558 | 0.479 / 0.489 | 0.533 / 0.538 |
| adm | 0.468 / 0.482 | 0.437 / 0.469 | 0.466 / 0.475 |
| glide | **0.769** / 0.789 | 0.689 / 0.555 | **0.772** / 0.763 |
| midjourney | 0.572 / 0.639 | 0.592 / 0.524 | 0.570 / 0.608 |
| **平均** | 0.5905 / 0.6140 | 0.5570 / 0.5133 | 0.5895 / 0.5915 |

---

### 5.4 三次运行横向对比（NLL AUROC，反映训练收益）

| Generator | epoch 1 | epoch 23 | epoch 31 | 趋势 |
|---|---|---|---|---|
| biggan | 0.769 | **0.808** | 0.665 | epoch 31 下降疑似校准集差异 |
| glide | 0.716 | **0.860** | 0.769 | epoch 23 最高（stale calib 放大了信号） |
| adm | 0.418 | 0.574 | 0.468 | 扩散模型不稳定 |
| **平均** | 0.581 | **0.645** | 0.591 | epoch 23 因 stale calib 虚高 |

注意：epoch 23 的 NLL AUROC 看似最高，但其 CONS 使用了 stale calib，且 NLL calib 是否也是 stale 版本需核实。epoch 31 的数字是迄今唯一全量可信结果。

### 5.5 关键观察

**CONS 对 GAN 有边际优势**：biggan CONS(0.687) > NLL(0.665)；glide COMB(0.772) > NLL(0.769)。CONS 在 GAN 检测上提供了独立于 NLL 的附加信息。

**CONS 对扩散无效甚至反向**：adm CONS AUROC=0.437 < 0.5，fake 图的 Δ 比真实图更小，排名被反转。sdv5/wukong 同样如此。

**旧版 COMB ≈ NLL**：在旧版 `|z_NLL| + |z_CONS|` 定义下，平均 0.5895 vs 0.5905，CONS 对 GAN 的微弱加成被扩散的拖累抵消。当前 `GMM-COMB` 尚未有新归档结果。

---

## 六、问题分析

### 6.1 为什么 CONS 对扩散无效

CONS < 0.5 意味着扩散图像的 Δ 比真实校准图像更接近 0（甚至更小）。这有几个可能的解释：

**解释 A：扩散 H 的空间一致性更高**  
扩散模型在去噪过程中，每步都向全局一致的方向更新，最终生成的 H patches 在空间上有更强的自相关。模型用 μ_B^real（来自真实图先验的预测）替换真实 H_B 后，对 A 的预测并不会剧烈改变，因为扩散 H 和真实图先验的预期纹理有重叠。

**解释 B：校准集与 val set 的分布偏移**  
校准集（COCO/DIV2K/GenImage-nature）和验证集（GenImage val/nature）来自不同来源，真实图本身可能有分布差异，导致 z 归一化不准。

**解释 C：50% mask 与训练 75% mask 的分布偏移**  
一致性评估用 50% mask（互补对），而模型训练用 75% mask。更多可见上下文时模型行为和训练时有差异，可能影响 μ_B^real 的准确性。

### 6.2 为什么 COMB 没有提升

历史结果里的 `COMB = |z_NLL| + |z_CONS|` 隐含假设 NLL 和 CONS 互相独立。实际上两者可能有相关性，且 CONS 对扩散的方向性错误（Δ 偏小而非偏大）会在这种简单相加中产生干扰。

这也是为什么当前代码已经改成 `GMM` 联合建模：先在真实校准集上学习 `(NLL, CONS)` 的联合分布，再用联合负对数似然做 OOD 分数，而不是把两个独立 `z` 生硬相加。

---

## 七、实验过程中的意外发现

### 7.1 Stale Cache 效应

在调试 cache invalidation 时发现：用 epoch 1 的校准统计去评估 epoch 23 的模型，GAN 检测 AUROC 反而更高，且随训练稳步提升。

这说明检测信号不只是"当前 NLL 是否异常"，还有：

> 模型从 epoch 1 到 epoch N 的训练过程中，这张图的 NLL **下降了多少**？

GAN 图的高频更简单，模型学得更快 → NLL 降幅更大 → 固定 epoch 1 基准后 z 分数更高。

### 7.2 与梯度的等价关系

训练期间 NLL 变化量与梯度积分等价：

```
ΔNLL(x) ≈ ∫ (∇_θ NLL(x) · Δθ_t) dt
```

这意味着**测试时的瞬时梯度 ∂NLL/∂θ 是训练学习量的代理**。对不同类型 AI 图，梯度的方向和范数预期不同：

- GAN 图：梯度方向偏离真实图的典型更新方向，范数偏大
- 扩散图：梯度方向与真实图接近（扩散被优化来骗过自然图像统计）→ 难以通过梯度范数/方向区分

### 7.3 残差各向异性假说

梯度范数和方向对扩散无效，因为扩散模型已被优化成让一阶（边缘统计）和二阶（纹理幅度）统计与真实图匹配。但扩散模型**没有被优化**的一个维度是：

**预测残差场的空间各向异性结构。**

定义每个 patch 位置的预测残差（即 NLL 对 H 的梯度）：

```
e_i = (H_i - mu_i) / sigma_i^2   即 ∂NLL/∂H_i
```

对真实图：自然纹理有主方向（边缘、条纹有取向），残差协方差矩阵 C = E[e_i ⊗ e_j] 有强各向异性（最大特征值 >> 均值特征值）。

对扩散图：DDPM 去噪过程每步向各向同性高斯靠近，生成的 H 的残差场趋向各向同性（C 接近数量矩阵）。

检测信号：

```python
e = (h_gt - mu) / log_sigma.exp().pow(2)   # (B, N, D)，仅 masked patches
C = e_flat.T @ e_flat / n_patches           # (D, D) 残差协方差
eigvals = torch.linalg.eigvalsh(C)
anisotropy = eigvals.max() / eigvals.sum()  # 越高 → 越各向异性 → 越像真实图
```

真实图 anisotropy 接近 1（有主方向）；扩散图 anisotropy 接近 1/D（各向同性）。

这是目前理论上最有根据、且扩散模型没有被专门训练来欺骗的候选信号，尚未实现和验证。

---

## 八、下一步计划

### 优先级 1：用当前代码口径重跑并归档完整结果

先补齐一套与当前代码严格对应的正式结果：`NLL + CONS + GMM-COMB + ACC`。不然代码和报告始终不同步，很多判断只能停留在“实现了但未验证”。

### 优先级 2：残差各向异性信号实现与验证

在 `compute_nll_scores` 基础上同时计算各向异性，加入为第四路信号。关键验证点：`adm / sdv5 / wukong` 是否比真实图更各向同性。

### 优先级 3：固定基准（stale calibration）评估模式

保留早期 epoch 的校准缓存作为永久基准，后续 epoch 均与其比较，正式化 stale cache 效应。信号可以定义为 `ΔNLL = NLL_epoch_fixed - NLL_current`，观察“模型学得更快的样本”是否更偏向某类假图。

### 优先级 4：把联合建模扩展到三维，必要时再开新架构分支

如果残差各向异性能提供增益，就把 `(NLL, CONS, anisotropy)` 一起纳入 `GMM / Mahalanobis` 联合评分；如果扩散瓶颈依然打不开，再考虑开启“visible H 进入 encoder”的新架构实验。

---

## 九、文件结构

```
Freq_MAE_2/5090/
  config.py     配置（路径、模型参数、N_CONSISTENCY_PAIRS、LAMBDA_SIGMA、GMM_K）
  dataset.py    数据集（TrainDataset / EvalDataset / collect_*_paths）
  losses.py     gaussian_nll（训练）/ image_nll_scores（逐图评估）
  model.py      FreqMAE（含 H_override 参数）
  train.py      训练脚本（torch.compile, AdamW, cosine LR, 断点续训, sigma 正则）
  evaluate.py   评估脚本（NLL + CONS + GMM-COMB + ACC，epoch-tagged 校准缓存）
  report.md     本文档
```

---

## 十、结论

Freq_MAE_2 在 Freq_MAE 的基础上引入了**跨 mask 一致性信号（CONS）**，试图把检测目标从“单 patch 高频是否异常”推进到“跨 patch 高频关系是否自洽”。

主要结论：
- CONS 对 GAN 类生成器有边际但实质性的改进
- CONS 对扩散类生成器无效，根本原因是扩散图的 H 内容与真实图先验的一致性和真实图本身相近
- 实验过程中发现了 stale calibration 效应，推动我们从“当前误差”转向思考“训练动力学”和“结构稳定性”
- 代码层面已经实现 `sigma` 正则、`GMM-COMB`、`ACC`、epoch-tagged 校准缓存与线程稳定性修复，但这些更新还需要新的正式结果来验证

核心瓶颈仍然是扩散模型检测。现有的幅度类和一致性类信号对扩散都不够稳，因此我现在最建议优先验证的新方向，不是立刻大改架构，而是**残差各向异性**这类更接近结构统计的信号。
