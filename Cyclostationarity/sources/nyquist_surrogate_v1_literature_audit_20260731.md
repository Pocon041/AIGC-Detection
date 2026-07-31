# Nyquist surrogate v1：一手文献复核（2026-07-31）

## 结论边界

没有一篇采样定理或生成取证论文能够证明“凡是生成图都必然留下可检测的固定 Nyquist 缺口”。现有一手文献能够共同支撑的是较弱、但与 v1 实现一致的命题：重采样和非理想上下采样会改变图像的频谱与局部统计；这种变化可以作为代理干预，从真实图学习一个检测方向；该方向是否迁移到未知生成器必须由实验验证。

## 支持 v1 建模逻辑的证据

| 来源 | 直接支持 | 不支持 |
|---|---|---|
| [Unser, Sampling—50 Years After Shannon, Proceedings of the IEEE 2000](https://bigwww.epfl.ch/publications/unser0001/) | 采样/重建是依赖信号空间、预滤波器与重建算子的投影问题；非带限信号存在近似误差 | 最终离散图像具有与生成来源一一对应的“Nyquist 合法/非法”标签 |
| [Popescu & Farid, Exposing Digital Forgeries by Detecting Traces of Resampling, IEEE TSP 2005](https://farid.berkeley.edu/downloads/publications/sp05.pdf) | 缩放、旋转等重采样会引入可检测的局部统计相关 | 这些相关只会出现在生成图，或能在强 JPEG/多次后处理后普遍保留 |
| [Zhang, Making Convolutional Networks Shift-Invariant Again, ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html) | 常用 stride/pooling 若未正确抗混叠会违反采样条件并引入 shift sensitivity | 网络内部 alias 必然以统一最终图像指纹出现 |
| [Durall et al., Watch Your Up-Convolution, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Durall_Watch_Your_Up-Convolution_CNN_Based_Generative_Deep_Neural_Networks_Are_CVPR_2020_paper.html) | 常见 CNN 上采样与自然图像频谱分布失配，且能用于检测 | 该失配对所有架构、训练目标与后处理不可消除 |
| [Tan et al., Rethinking the Up-Sampling Operations..., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html) | 上采样造成的局部邻像素依赖比单纯全局频谱更接近机制，并能跨多类生成器迁移 | NPR 的真假监督训练等同于 strict real-only，或其结果直接验证 v1 的分数 |
| [Wainwright & Simoncelli, Scale Mixtures of Gaussians and the Statistics of Natural Images, NeurIPS 1999](https://papers.nips.cc/paper/1750-scale-mixtures-of-gaussians-and-the-statistics-of-natural-images) | 自然图像多尺度系数具有重尾及邻域/跨尺度条件依赖，支持先建模自然条件关系再分析残差 | 仅靠条件均值或独立高斯即可完整描述自然高频统计 |
| [Wang & Simoncelli, Local Phase Coherence and the Perception of Blur, NeurIPS 2003](https://ece.uwaterloo.ca/~z70wang/publications/nips03.html) | 自然图像存在 coarse-to-fine 局部相位可预测性，模糊会破坏这种关系 | 相位异常是神经生成独有，而不是 blur/resize/codec 的共同结果 |

## 约束强理论叙述的证据

| 来源 | 对 v1 叙述的限制 |
|---|---|
| [Vaidyanathan & Hoang, The perfect-reconstruction QMF bank, IEEE 1987](https://authors.library.caltech.edu/records/0mefx-ab702) | 临界抽取可在多通道分析—合成滤波器组中完美重建，因此“出现下采样就必然端到端丢失”不成立 |
| [Odena et al., Deconvolution and Checkerboard Artifacts, Distill 2016](https://distill.pub/2016/deconv-checkerboard/) | 棋盘格可由转置卷积重叠不均产生，也可通过 resize-convolution 等设计缓解；它是架构相关线索，不是 Nyquist 普适定理 |
| [Chandrasegaran et al., A Closer Look at Fourier Spectrum Discrepancies..., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chandrasegaran_A_Closer_Look_at_Fourier_Spectrum_Discrepancies_for_CNN-Generated_Images_CVPR_2021_paper.html) | 仅改变末端上采样即可形成频谱一致的反例并绕过频谱检测，说明高频衰减不是生成图内在属性 |
| [Karras et al., Alias-Free Generative Adversarial Networks, NeurIPS 2021](https://nvlabs.github.io/stylegan3/) | 通过连续信号解释、滤波非线性和高质量重采样可显著抑制 alias/坐标泄漏，直接否定“所有生成器必有简单 alias 峰” |

## 对本项目的审计结论

v1 的最稳妥定位是 **real-only sampling-loss surrogate detector**，不是 Nyquist violation detector。它的因果对象是我们施加在真实图上的 `downsample-upsample` 干预；生成标签上的表现只说明若干生成器的条件频谱残差与该干预方向部分重合。v2 中 Gaussian blur 的区分度高于 held-out down-up，进一步要求把 v1 的当前机制标注为 `generic low-pass/sharpness`，直到 MTF-matched 负对照能够分离 alias-fold 与普通 baseband attenuation。
