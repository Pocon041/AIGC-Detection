# Freq_MAE_3 实验记录

我们将 AIGC 检测理解为一个 real-only 的 anomaly detection 问题：自然图像是 In-Distribution，AIGC 图像是在视觉统计上偏离自然图像先验的 Out-of-Distribution 样本。

借用 covariate shift 的视角，我们不把问题简单理解成“真假二分类”，而是拆成两部分来看：

- 低频 `L` 主要承载语义轮廓、布局和大结构
- 高频 `H` 主要承载纹理、锐利边缘和局部感知细节

因此，我们真正关心的问题不是“整体像不像真图”，而是：

> 在给定低频语义 `L` 的条件下，高频细节 `H` 是否符合自然图像的条件先验？

## 实验

### 省流

> 先对图像做高斯模糊，把图像分成低频 `L` 和高频 `H`。然后只对高频做 patch 级 masking。`Freq_MAE_3` 的核心改动是：不再让 `Encoder` 只看 `L`、再在 `Decoder` 里注入 `H_visible`，而是直接构造 `x_mix = L + (1-mask)H` 送入 `Encoder`。模型输出 masked 高频的高斯分布参数 `(mu, log_sigma)`，并用 `NLL`、`CONS` 和 `GMM-COMB` 作为异常分数。

> 一句话概括：给定低频轮廓和可见高频上下文，被遮蔽高频有多意外、是否自洽。

### 数据划分与用途

先说明一个很关键的事实：**当前代码并不是严格意义上的 train / val / calib / test 四个互斥划分**，而是更接近下面这套结构：

- 训练集：用于参数学习
- 校准集：用于估计 real-only 分数分布与阈值
- 最终评估集：按生成器分别评估 real / fake

严格来说，当前代码里**没有单独的 validation set** 用于 early stopping 或选模。

#### 训练集

训练集由 `collect_train_paths()` 收集，全部都是 real 图像，来源包括：

- `COCO/train2017`
- `Flickr2K/Flickr2K_HR`
- `DIV2K_train_HR`
- `DIV2K_valid_HR`
- `GenImage Tiny` 中每个生成器目录下的 `train/nature`

当前生成器列表包括：

- `imagenet_ai_0419_biggan`
- `imagenet_ai_0419_vqdm`
- `imagenet_ai_0424_sdv5`
- `imagenet_ai_0424_wukong`
- `imagenet_ai_0508_adm`
- `imagenet_glide`
- `imagenet_midjourney`

训练集用途只有一个：**训练 FreqMAE 参数**。

训练预处理为：

- 如果图像短边小于 `256`，先等比放大到至少能裁出 `256×256`
- `RandomCrop(256)`
- `RandomHorizontalFlip()`
- `ToTensor()`
- `Normalize([0.5]*3, [0.5]*3)`，即把像素归一化到 `[-1, 1]`

#### 验证集

当前代码里**没有独立验证集**。

也就是说：

- 训练过程中没有单独加载 `val loader`
- 没有用验证集做 early stopping
- 没有用验证集选阈值
- `best.pt` 也是按**训练集上的 NLL loss** 选出来的，不是按验证集指标选出来的

这一点需要在汇报时说清楚，否则别人很容易默认你有一个标准 validation split。

#### 校准集

校准集由 `collect_calib_paths()` 收集，也全部都是 real 图像，来源包括：

- `GenImage Tiny` 中每个生成器目录下的 `train/nature`
- `COCO/train2017`
- `COCO/val2017`
- `DIV2K_train_HR`
- `DIV2K_valid_HR`

校准集的作用不是训练，而是：

- 计算 real 图像上的 `NLL` 分布均值和标准差
- 计算 real 图像上的 `CONS` 分布均值和标准差
- 拟合 `(NLL, CONS)` 的 GMM 联合分布
- 得到 z-score 阈值和 `COMB` 阈值

校准集预处理使用评估模式：

- `Resize(256)`
- `CenterCrop(256)`
- `ToTensor()`
- `Normalize([0.5]*3, [0.5]*3)`

这里还有一个需要实话实说的问题：**当前训练集和校准集并不是严格去重隔离的**。例如 `COCO/train2017`、`DIV2K_train_HR`、`DIV2K_valid_HR`、以及各生成器的 `train/nature`，同时出现在训练集和校准集中。代码只是在各自集合内部做了去重，并没有做 train/calib 之间的互斥划分。

因此，当前校准更接近“用一批 real 图估计分数分布”，而不是严格独立于训练的 hold-out calibration。

#### 测试集

当前最终评估使用的是 `collect_val_paths(generator)` 收集到的每个生成器自己的 `val` 划分：

- real：`<generator>/val/nature`
- fake：`<generator>/val/ai`

也就是说，对每一个生成器，都会取一组 real 图和一组 fake 图，然后分别计算：

- `NLL`
- `CONS`
- `COMB`
- `AUROC`
- `AUPR`
- `ACC`

所以如果一定要按常见说法来叫，这里的“测试集”其实就是 `GenImage Tiny` 各生成器目录下的 `val` split。

换句话说，**代码里的 `val` 在功能上承担的是最终测试集的角色**，而不是训练期 validation 的角色。

### 频域分离

```python
L = GaussianBlur(x, sigma=2.0, kernel=13)
H = x - L
```

其中：

- `L` 是低频，主要包含轮廓、形状和明暗结构
- `H` 是高频，主要包含纹理、细边缘和局部感知细节

### 整体流程

#### patchify

图像大小为 `256×256`，patch 大小为 `16×16`，因此每张图共有 `256` 个 patch。分 patch 后分别得到：

- `L_patches ∈ R^{B×256×768}`
- `H_patches ∈ R^{B×256×768}`

#### 构造频域 mask 与 `x_mix`

随机选择 `75%` patch 作为 masked 位置。注意：这里的 `mask=True` 不是整块 patch 消失，而是该 patch 的高频被擦除，只保留低频。

`Freq_MAE_3` 的核心输入为：

```python
x_mix = L_patches + (1 - mask) * H_context
```

其中：

- visible patch：`x_mix_i = L_i + H_i`，也就是完整原 patch
- masked patch：`x_mix_i = L_i`，只剩模糊轮廓

如果做 `CONS` 评估，则 `H_context` 可以被 `H_override` 替换。

#### Encoder

`Encoder` 是一个标准的 ViT 风格 Transformer encoder，但这里没有 `cls token`，而是让全部 `256` 个 patch token 全程保留并参与自注意力。

具体结构如下：

- 输入维度：每个 patch 是 `16×16×3 = 768` 维
- `patch_embed`：一个线性层，把 `768 -> 512`
- `enc_pos_embed`：可学习的位置编码，形状为 `(1, 256, 512)`
- `mask_embed`：可学习的 mask 指示嵌入，形状为 `(1, 1, 512)`，只加在 masked 位置上
- `encoder_blocks`：共 `6` 层 Transformer block
- 每层 block 都由以下部分组成：
  - `LayerNorm`
  - `Multi-Head Self-Attention`，`8` 个头，每头维度 `512 / 8 = 64`
  - 残差连接
  - `LayerNorm`
  - 两层 MLP：`512 -> 2048 -> 512`，中间激活为 `GELU`
  - 第二个残差连接
- 最后接一个 `enc_norm = LayerNorm(512)`

因此，单层 block 的计算形式可以写成：

```text
x = x + MSA(LN(x))
x = x + MLP(LN(x))
```

这里的关键点是：visible patch 的真实高频信息已经在 `x_mix` 中进入了 `Encoder`，因此模型从第一层 self-attention 开始，就可以利用跨 patch 的真实高频上下文建立关联，而不是像旧版那样等到 `Decoder` 才注入。

`Encoder` 输出与 patch 位置对齐的 token，形状为 `(B, 256, 512)`。

#### Decoder

`Decoder` 的职责不是再去融合额外的可见高频，而是把 `Encoder` 已经编码好的上下文表征还原成每个 patch 对应的高频分布参数。

具体结构如下：

- `dec_proj`：线性层，把 `Encoder` 输出从 `512 -> 256`
- `dec_pos_embed`：可学习的位置编码，形状为 `(1, 256, 256)`
- `decoder_blocks`：共 `4` 层 Transformer block
- 每层 block 的结构与 `Encoder` 同型，但维度更小：
  - `LayerNorm`
  - `Multi-Head Self-Attention`，`8` 个头，每头维度 `256 / 8 = 32`
  - 残差连接
  - `LayerNorm`
  - 两层 MLP：`256 -> 1024 -> 256`，中间激活为 `GELU`
  - 第二个残差连接
- 最后接一个 `dec_norm = LayerNorm(256)`
- 输出头 `head`：线性层，把 `256 -> 768 × 2 = 1536`

之所以乘 `2`，是因为模型对每个 patch 的高频不是只预测一个点估计，而是预测一个高斯分布的两个参数：

- `mu ∈ R^{B×256×768}`
- `log_sigma ∈ R^{B×256×768}`

也就是说，`head(dec)` 的输出先在最后一个维度上 `chunk(2)`，拆成 `mu` 和 `log_sigma`。随后 `log_sigma` 会被裁剪到 `[-8, 8]`，防止数值过大或过小导致训练和评估不稳定。

这也说明当前 `Decoder` 不是“重建 RGB 图像”，而是在 patch 级别上预测 masked 高频的条件概率分布参数，用于后续的 Gaussian NLL。

#### Loss

训练损失是 masked 高频 patch 上的 Gaussian NLL：

```python
NLL = 0.5 * ((H_gt - mu) / sigma)**2 + log_sigma
```

只在 `mask=True` 的 patch 上取均值。

当前训练时还加入 `sigma` 正则：

```python
loss = nll_loss + lambda_sigma * log_sigma[mask].mean()
```

其中 `lambda_sigma = 0.01`。

### 判别信号

#### NLL

对每张图做 `K=8` 次随机 mask，得到 8 个逐图 NLL，再取均值作为最终分数。检测时用校准集做双侧 z-score 标准化，在 `α=0.05` 下判异常。

#### CONS

`CONS` 用来衡量模型在“交替补全”时是否自洽。

1. 用互补 mask `A/B` 做两次真实前向，得到 `μ_A^{real}`、`μ_B^{real}`
2. 再把对侧预测当作 visible 高频上下文，通过 `H_override` 做两次虚拟前向，得到 `μ_A^{virtual}`、`μ_B^{virtual}`
3. 比较真实上下文与虚拟上下文下的 NLL 差值

```text
Δ = [NLL(H_A | μ_A^{virtual}) - NLL(H_A | μ_A^{real})]
  + [NLL(H_B | μ_B^{virtual}) - NLL(H_B | μ_B^{real})]
```

在 `Freq_MAE_3` 中，`H_override` 直接改变的是 `Encoder` 输入，而不是旧版 `Decoder` 侧的注入上下文，因此 `CONS` 理论上会更敏感。

#### GMM-COMB

用校准集上的 `(NLL, CONS)` 拟合 `GaussianMixture`。当前代码 `GMM_K = 1`，即对二维联合分布做单高斯建模。综合分数定义为联合负对数似然，阈值取校准集 95% 分位数。

## 当前结果

以下表格是当前阶段手头结果，主要用于说明趋势；如果后续按当前 `Freq_MAE_3` 代码完整重跑，则以新结果为准。

| 生成器 | NLL AUROC | NLL AUPR | CONS AUROC | CONS AUPR | COMB AUROC | COMB AUPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| imagenet_ai_0419_biggan | 0.703 | 0.713 | 0.866 | 0.729 | 0.754 | 0.634 |
| imagenet_ai_0419_vqdm | 0.584 | 0.597 | 0.564 | 0.556 | 0.594 | 0.586 |
| imagenet_ai_0424_sdv5 | 0.519 | 0.511 | 0.486 | 0.471 | 0.503 | 0.491 |
| imagenet_ai_0424_wukong | 0.514 | 0.534 | 0.521 | 0.497 | 0.542 | 0.539 |
| imagenet_ai_0508_adm | 0.538 | 0.553 | 0.586 | 0.547 | 0.500 | 0.487 |
| imagenet_glide | 0.828 | 0.836 | 0.891 | 0.775 | 0.815 | 0.745 |
| imagenet_midjourney | 0.598 | 0.665 | 0.664 | 0.597 | 0.573 | 0.581 |

从现有表格可以先得到几个现象：

- `biggan` 和 `glide` 上，`NLL` 与 `CONS` 都比较强，尤其 `CONS` 提升更明显
- `sdv5`、`wukong`、`adm` 这类扩散模型上，结果仍然接近随机
- `vqdm` 和 `midjourney` 处在中间地带，说明它们既不像强 GAN 那样容易抓，也没有像扩散那样完全贴近真实分布
- `COMB` 目前没有稳定超过最优单信号，说明联合建模还没有真正解决扩散检测问题

## 思路历程

最初我们考虑过从潜变量层面拆出 `z_core` 和 `z_redundant`，但这条路很快遇到几个问题：

- AE/VAE 的隐变量高度耦合，很难明确对应“语义”和“冗余”
- 即使强行定义 `z_core` 与 `z_redundant`，也无法保证生成器真的把自然/合成差异集中编码在某一部分变量里
- 我们的训练是 real-only，不是有监督真假二分类，因此更合理的目标是学习自然图像先验，而不是先假设一套潜变量解耦

因此后来把问题重新表述为 real-only 的 OOD / anomaly detection：

- 用真实图学习一个“给定低频条件下，高频应该长什么样”的模型
- 再看测试图在这个条件先验下是否异常

相比在隐空间里硬拆变量，直接在像素域做频率分离有两个优点：

- 语义与细节的分工更直观，解释成本更低
- 可以直接控制“保留什么、擦掉什么”，实验设计更透明

## 做 mask 的本质

这里的 mask 不是普通 spatial MAE 那种“把整块 patch 删掉”，而是：

- 保留 patch 的空间位置
- 保留 patch 的低频轮廓
- 只擦除该 patch 的高频细节

换句话说，它不是“让模型猜这一块是什么”，而是：

> **让模型猜：这块已经知道大轮廓了，那它本来应该有怎样的自然高频细节。**

这也是为什么我们说它更像一种频域条件补全，而不是传统的整块缺失补全。

## 当前版本的优点

- visible 高频从第一层 `Encoder` self-attention 就参与建模
- `H_override` 直接作用在 `Encoder` 输入，因此 `CONS` 的语义比旧版更强
- 没有丢掉空间位置，只是对 masked patch 擦掉了高频细节
- 任务定义更贴近“自然图像高频先验”而不是简单重建误差

## 当前版本的风险

- masked patch 仍然保留 `L_i`，模型可能走“根据模糊轮廓直接补细节”的局部捷径
- 因此 `Freq_MAE_3` 虽然结构更符合直觉，但不保证检测一定优于 `Freq_MAE_2`
- 现阶段最需要的不是继续堆新理论，而是用同一评估口径把 v2 与 v3 完整对比

## 当前可以下的结论

- `NLL` 和 `CONS` 对 `biggan`、`glide` 这类 GAN 仍然有效
- 对 `sdv5`、`wukong`、`adm` 这类扩散模型，现有结果仍接近随机
- `CONS` 在部分 GAN 上比 `NLL` 更强，但对扩散没有稳定收益
- `COMB` 目前也没有显示出稳定超过最优单信号的优势

## 下一步

- 先用当前 `Freq_MAE_3` 代码完整重跑一版结果，确保表格与代码口径完全一致
- 再做和 `Freq_MAE_2` 的控制变量对比
- 重点看 `sdv5`、`wukong`、`adm` 是否真的改善
- 如果确认 masked patch 的局部低频捷径明显，再考虑削弱 masked 位置的低频输入，或者加更强的上下文约束
