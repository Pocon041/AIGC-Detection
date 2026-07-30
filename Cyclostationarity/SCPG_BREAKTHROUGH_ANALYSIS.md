# SCPG：从径向异常到有符号条件增益

## 结论

当前最值得继续的检测算子不是继续扩展静态循环频率或 Polyphase
统计，而是：

\[
\boxed{
S_{\mathrm{SCPG}}(x)=d^\top z(x)
}
\]

其中 \(z(x)\) 是冻结条件高频预测器在九个 SWT 子带上的有符号预测
增益残差，\(d\) 是仅由三个 GenImage 生成器估计并随后冻结的共享方向。

第二阶段留出验证得到：

\[
\operatorname{MacroAUC}_{\mathrm{external}}
=0.7271,
\qquad
95\%\ \mathrm{CI}=[0.6909,0.7624].
\]

五个外部来源的 AUROC 均大于 \(0.5\)：

| 来源 | AUROC |
|---|---:|
| VQDM | 0.6409 |
| GLIDE | 0.9595 |
| Midjourney | 0.7507 |
| LSUN-bedroom / ADM | 0.6580 |
| Chameleon pooled | 0.6266 |

三个参与方向发现的生成器，在未用于方向估计的各 \(32+32\) 张留出图像
上也都复现：

| 来源 | AUROC |
|---|---:|
| SD-v1.5 holdout | 0.6641 |
| Wukong holdout | 0.6670 |
| ADM/ImageNet holdout | 0.6758 |

冻结门槛全部通过。该结果支持继续做独立确认和因果识别，但还不能声称
发现了通用生成机制。

## 一、为什么原来的 CPG 在 LSUN 上失败

每个子带 \(k\) 的条件预测增益为：

\[
g_k(x)=
\log
\frac{
\operatorname{MSE}_{\mathrm{cond},k}(x)+\epsilon
}{
\operatorname{MSE}_{\mathrm{uncond},k}(x)+\epsilon
}.
\]

在冻结 ImageNet-real Q75 几何下进行有符号标准化：

\[
z_k(x)=
\frac{g_k(x)-m_k}{s_k}-\ell_k,
\]

其中 \(m_k,s_k,\ell_k\) 分别是 robust center、robust scale 和
Ledoit-Wolf reference location。

原 CPG 的 \(T_{GM}\) 对每个 \(z_k\) 做 Mahalanobis 平方并跨子带平均：

\[
T_{GM}(x)
\approx
\frac{1}{K}
\sum_{k=1}^{K}z_k(x)^2.
\]

平方有两个后果：

1. 丢掉了 fake 相对 real 朝哪个方向偏移；
2. 把任何真实域偏移也当成异常。

因此，当 LSUN real 和 LSUN fake 都偏离 ImageNet reference 时，
径向距离会把 source shift 与 fake shift 混在一起。LSUN 目标域重新训练
预测器后，径向 \(T_{GM}\) 仍只有约 \(0.538\)，并不意味着有符号的
fake-minus-real 方向不存在。

SCPG 保留符号：

\[
S_{\mathrm{SCPG}}(x)
=
\sum_{k=1}^{9}d_k z_k(x),
\qquad
\lVert d\rVert_2=1.
\]

冻结方向为：

\[
\begin{aligned}
d=&[
0.5681,
-0.0310,
-0.0605,
0.8051,
-0.0382,\\
&-0.0873,
0.1183,
0.0004,
-0.0356
]^\top,
\end{aligned}
\]

子带顺序为：

\[
[
j1_D,j1_H,j1_V,
j2_D,j2_H,j2_V,
j3_D,j3_H,j3_V
].
\]

高分的主要含义是：在细尺度和中尺度对角细节上，低频条件相对无条件
基线带来的预测改善更弱，即生成图的对角高频与低频语境之间更不符合
冻结自然图像关系。

## 二、Chameleon zero-shot 审计

Chameleon 没有来源说明、prompt、生成器标签或可用的 generator strata，
因此只能报告 pooled AUROC，不能报告 Macro-AUROC。

协议前 JPEG 元数据审计发现：

- 抽样的 2000 张 real 全部属于同一个量化表/4:2:0 signature；
- fake 抽样有 7 个 signature，其中主 signature 占 93.1%；
- real 与 fake 的精确 codec signature 交集为 0。

所以 native 比较被强烈 codec-history 混杂。冻结协议把统一解码后
Q75/4:2:0 二次编码作为 primary：

\[
\operatorname{AUC}(T_{GM})=0.6580,
\qquad
95\%\ \mathrm{CI}=[0.6112,0.7037].
\]

native companion 为 \(0.6639\)。二者差异的 CI 为：

\[
[-0.0143,0.0033].
\]

在看过 primary 后执行的近似首次 JPEG 历史敏感性分析中，将每张 fake
补上配对 real 的量化表、子采样和裁剪网格相位，再统一 Q75：

\[
\operatorname{AUC}(T_{GM})=0.6545,
\qquad
95\%\ \mathrm{CI}=[0.6085,0.7008].
\]

因此，该 pooled 分离未被这一近似 JPEG 历史模拟消除。但该操作无法删除
fake 原有的编码历史，所以仍不能声称 codec independence。

内部 ImageNet calibration 的 \(5\%\) 阈值在 Chameleon real 上产生
\(8.2\%\) 的经验 FPR，再次表明外部域不满足 conformal exchangeability。

## 三、结构审计

SCPG 的信号主要集中在两个对角子带：

| 审计分数 | 外部 Macro-AUROC |
|---|---:|
| 完整冻结 SCPG | 0.7271 |
| \(j1_D\) 单子带 | 0.7391 |
| \(j2_D\) 单子带 | 0.6680 |
| \(j1_D+j2_D\) | 0.7261 |
| 删除 \(j1_D\) | 0.6734 |
| 删除 \(j2_D\) | 0.7370 |

这说明它不是某一个子带失效就完全崩溃，但也不是九个子带均匀提供证据。
完整方向保持冻结，不能根据这次结果改成 \(j1_D\) 单子带。

对角集中带来三个必须优先排除的替代解释：

1. SWT family 或边界处理特异性；
2. JPEG 方块和对角 DCT 结构；
3. 某些生成器共享的纹理锐化/平滑策略，而非 U-Net Nyquist 机制。

## 四、理论边界：奈奎斯特定理给了什么，没有给什么

对下采样算子 \(D\)，若输入不满足新的奈奎斯特带宽：

- 不预滤波会发生谱折叠；
- 正确预滤波会删除新 Nyquist 频率以上的成分。

这给出了严格的多速率机制变量。但是它没有直接推出：

\[
\text{任何生成图的最终像素}
\quad\text{都包含同方向、可检测的静态频谱缺口}.
\]

原因是生成网络不是把一张固定自然图像无损传过 U-Net 再恢复。后续非线性
卷积、skip connection、噪声注入和 decoder 可以重新合成高频；自然图像
自身也经历光学低通、传感器采样、demosaic、resize 和 JPEG。Alias-Free
GAN 的结果还说明，生成器架构可以显式抑制不需要的 aliasing。

因此，奈奎斯特理论更适合作为：

\[
\boxed{\text{因果干预的设计原则}}
\]

而不是：

\[
\boxed{\text{无需额外假设的像素域类分离定理}}.
\]

相关一手工作：

- [Making Convolutional Networks Shift-Invariant Again](https://arxiv.org/abs/1904.11486)
  说明常见 stride/pooling 会违反采样条件，抗混叠预滤波可改善稳定性。
- [Alias-Free Generative Adversarial Networks](https://arxiv.org/abs/2106.12423)
  将生成器中的坐标粘连追溯到 aliasing，并用连续信号视角重构生成器。
- [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233)
  是本地 ADM/guided-diffusion 路线所对应的生成架构基础。
- [DIRE](https://arxiv.org/abs/2303.09295) 和
  [FIRE](https://arxiv.org/abs/2412.07140)
  也表明“模型响应/重建误差”通常比孤立的静态频谱更适合构造检测信号。

## 五、真正的破解方向

### 5.1 检测层：保留 SCPG，不再回到径向距离

当前像素级算子固定为：

\[
S_{\mathrm{SCPG}}(x)=d^\top z(x).
\]

下一次独立确认必须：

1. 使用从未参与方向探索的新 generator/source；
2. real 与 fake 按内容来源、分辨率和 codec history 尽量匹配；
3. 保持 predictor、Q75 preprocessing、\(d\) 和分数方向不变；
4. 同时报告 AUROC、source Macro-AUROC 和目标真实域 FPR；
5. 不再用 Chameleon pooled 结果替代 generator-stratified 结果。

### 5.2 机制层：用配对 decoder 干预识别方向

Phase C 已经否定“对现有 decoder 急性插入抗混叠滤波会选择性削弱固定
循环频率”这一具体命题。因此下一步不能只换一个频率继续急性 patch。

更强的因果实验应训练或微调一对 matched decoder：

\[
G_{\mathrm{std}}(z),
\qquad
G_{\mathrm{aa}}(z),
\]

二者使用相同训练图像、latent、初始化策略、参数量和训练预算，唯一差异是
标准 multirate block 与正确抗混叠 block。对相同 latent 得到配对输出：

\[
x_i^{\mathrm{std}}=G_{\mathrm{std}}(z_i),
\qquad
x_i^{\mathrm{aa}}=G_{\mathrm{aa}}(z_i).
\]

定义配对变化：

\[
\Delta_i
=
z(x_i^{\mathrm{std}})
-z(x_i^{\mathrm{aa}}).
\]

使用 shrinkage covariance 识别干预方向：

\[
d_{\mathrm{int}}
=
\frac{
(\widehat\Sigma_\Delta+\lambda I)^{-1}
\overline\Delta
}{
\left\|
(\widehat\Sigma_\Delta+\lambda I)^{-1}
\overline\Delta
\right\|_2
}.
\]

核心机制检验不是 fake AUROC，而是：

\[
\operatorname{LowerCI}_{95\%}
\left[
d_{\mathrm{SCPG}}^\top
\overline\Delta
\right]
>0
\]

以及：

\[
\operatorname{LowerCI}_{95\%}
\left[
\cos(d_{\mathrm{int}},d_{\mathrm{SCPG}})
\right]
>0.
\]

若抗混叠干预确实沿着当前检测方向降低异常，并能在第二种 decoder 架构上
复现，才可以把 SCPG 与 Nyquist/multirate 机制连接起来。

### 5.3 必须存在的匹配控制

抗混叠会改变整体 PSD 和视觉质量，因此需要：

- 与干预输出具有匹配 PSNR/LPIPS 的 output blur control；
- 匹配径向 PSD drop、但不改变内部 multirate block 的 output control；
- real image 上施加同等强度的后处理控制；
- JPEG Q75、resize、90° rotation 和 crop phase 稳定性；
- 至少两种 decoder family 的独立复现。

进入机制 D1 必须同时满足：

\[
\operatorname{LowerCI}_{95\%}
\left[
S_{\mathrm{SCPG}}(x^{\mathrm{std}})
-S_{\mathrm{SCPG}}(x^{\mathrm{aa}})
\right]>0,
\]

\[
\operatorname{LowerCI}_{95\%}
\left[
\Delta_{\mathrm{decoder}}
-\Delta_{\mathrm{PSD-control}}
\right]>0,
\]

\[
\operatorname{LowerCI}_{95\%}
\left[
\cos(d_{\mathrm{int}},d_{\mathrm{SCPG}})
\right]>0.
\]

否则应把 SCPG 定位为有效的经验检测方向，而不是奈奎斯特因果证据。

## 六、变分推断的当前位置

VI-0/VI-0b 的 real-only prior gate 已失败，而当前提升来自保留条件均值
增益的符号，不来自增加 latent uncertainty 或更复杂的尺度建模。

因此目前不应把变分模块并入主分数。只有在独立 SCPG 确认后，才值得把
posterior uncertainty 用于：

- 对 SCPG 输出置信区间；
- 对局部 patch 证据做 heteroscedastic weighting；
- 分离 epistemic source shift 与 aleatoric high-frequency uncertainty。

变分推断在这里应服务于校准和证据加权，不能替代机制方向本身。

## 最终状态

\[
\boxed{
\text{CPG universal radial route: No-Go}
}
\]

\[
\boxed{
\text{SCPG signed direction: holdout Go，进入独立确认}
}
\]

\[
\boxed{
\text{Nyquist causal claim: 尚未建立，需 matched-decoder intervention}
}
\]
