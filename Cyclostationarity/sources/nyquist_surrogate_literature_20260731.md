# Nyquist-surrogate 文献证据账本（2026-07-31）

## 检索边界

- 研究问题：能否在严格 Real-Only 约束下，从多率采样/生成网络上下采样机制中导出比普通频谱能量更具泛化性的 AIGC 检测算子？
- 排除：把固定 checkerboard、单一频谱峰、径向高频衰减或 test-time 再降采样响应直接当成 Nyquist 的必然后果。
- 来源优先级：IEEE/ACM 原论文、CVPR/ICCV/WACV/NeurIPS/JMLR/PMLR 官方论文页、作者或机构论文页；近期 arXiv 只作为待验证旁证。
- 检索主题：sampling theorem、generalized sampling、perfect-reconstruction filter banks、polyphase sampling、resampling forensics、natural-image wavelet statistics、alias-free generators、AIGC detection、real-only/zero-shot anomaly detection。

## 一手证据矩阵

| 主题 | 一手来源 | 可支持的结论 | 不能据此声称 |
|---|---|---|---|
| 现代采样理论 | [Unser, Sampling—50 Years After Shannon](https://bigwww.epfl.ch/publications/unser0001/) | 采样是对连续/函数空间模型的投影与重建问题；其结论依赖信号空间和采样算子 | 任意最终离散数组存在一个可直接检验的“Nyquist 合法性”标签 |
| 广义多通道采样 | [Papoulis, Generalized Sampling Expansion](https://doi.org/10.1109/TCS.1977.1084284) | 多个线性系统的互补采样流可以共同恢复信号 | 单一路径低通/高通足以表达所有采样信息 |
| 完美重建滤波器组 | [Vaidyanathan & Hoang, PR QMF bank](https://authors.library.caltech.edu/records/0mefx-ab702) | 临界抽取在满足 polyphase 完美重建条件时不必造成端到端信息损失 | 网络中出现 downsample 就必然在输出留下非零 null space |
| polyphase 图像重采样 | [Polyphase antialiasing in resampling of images](https://doi.org/10.1109/TIP.2005.854493) | 重采样的 alias 可在 polyphase 表示下按相位分支分析 | 全局功率谱是唯一或最充分的重采样表征 |
| 经典重采样取证 | [Popescu–Farid](https://farid.berkeley.edu/downloads/publications/sp05.pdf) | 插值/重采样可引入局部统计相关；压缩会干扰这些线索 | 真实图未经历 resize/JPEG，或生成图一定显式经历同一插值器 |
| 超越周期性的取证界 | [Pasquini–Böhme, KLD bounds](https://informationsecurity.uibk.ac.at/pdfs/PB2017_IHMMSEC.pdf) | 重采样可通过局部 covariance/KLD 被区分，证据不必限于 cyclostationary peak | 该一维 AR/Wishart 模型可直接证明 AIGC 可分性 |
| CNN 采样定理问题 | [Azulay–Weiss, JMLR 2019](https://www.jmlr.org/papers/v20/19-519.html) | CNN 的 subsampling 会违反采样条件，抗混叠只能部分缓解 shift sensitivity | 最终生成图必然留下统一频谱指纹 |
| 抗混叠 CNN | [Zhang, ICML 2019](https://proceedings.mlr.press/v97/zhang19a.html) | 在 subsampling 前低通能改善 shift invariance | BlurPool 可消除网络中所有 alias 或给出检测定理 |
| polyphase 置换不变性 | [APS, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chaman_Truly_Shift-Invariant_Convolutional_Neural_Networks_CVPR_2021_paper.html)；[LPS, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/e87b1e06be8c3594c810e8991e77ea40-Abstract-Conference.html) | 输入平移会使 polyphase 分量置换；相位选择/聚合可构造严格 shift-consistent 算子 | 固定左上角相位统计具有天然稳定性 |
| 生成器 checkerboard | [Odena et al., Distill 2016](https://distill.pub/2016/deconv-checkerboard/) | 转置卷积重叠不均可造成棋盘格 | 所有生成器、所有尺度、所有后处理都保留棋盘格 |
| 生成频谱失配 | [Durall et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Durall_Watch_Your_Up-Convolution_CNN_Based_Generative_Deep_Neural_Networks_Are_CVPR_2020_paper.html) | 常见 up-convolution 与真实频谱分布失配有关 | 失配不可由结构修改或训练补偿 |
| 固定频谱反例 | [Chandrasegaran et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Chandrasegaran_A_Closer_Look_at_Fourier_Spectrum_Discrepancies_for_CNN-Generated_Images_CVPR_2021_paper.html) | 仅修改最后上采样步骤即可移除高频衰减差异并绕过检测器 | 径向频谱衰减是生成图的内在属性 |
| 生成模型频率偏置 | [Schwarz et al., NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/96bf57c6ff19504ff145e2a32991ea96-Abstract.html) | 上采样器、判别器下采样及低幅频率共同影响频谱；生成器可补偿 checkerboard | 单一上采样器决定最终输出的全部频率统计 |
| alias-free 生成器 | [StyleGAN3, NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/076ccd93ad68be51f23707988e934906-Abstract.html) | 非理想重采样和点非线性都会产生 alias；经滤波的非线性和高质量滤波可显著抑制坐标泄漏 | “所有生成器必有简单 alias 峰” |
| U-Net/DiT 反例 | [U-Net](https://arxiv.org/abs/1505.04597)；[DiT](https://arxiv.org/abs/2212.09748) | 高分辨率 skip 可绕过瓶颈，DiT 可不采用经典卷积 U-Net | 所有 AIGC 都经历相同的 U-Net 信息瓶颈 |
| 邻像素上采样关系 | [NPR, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Tan_Rethinking_the_Up-Sampling_Operations_in_CNN-based_Generative_Network_for_Generalizable_CVPR_2024_paper.html) | 局部邻像素关系比全局频谱更接近 upsampling 机制；其 NPR 是固定 2x2 相对差后再训练分类器 | NPR 是 Real-Only；其 ProGAN 真假监督结论可直接用于我们的开放世界阈值 |
| 自然图像重尾/尺度依赖 | [Wainwright–Simoncelli, NeurIPS 1999](https://papers.nips.cc/paper/1750-scale-mixtures-of-gaussians-and-the-statistics-of-natural-images) | wavelet 系数具有重尾和跨位置/尺度的方差依赖；共享隐尺度 GSM 比单高斯更合理 | 高频均值和独立方差足以描述自然图像联合统计 |
| 局部相位一致性 | [Wang–Simoncelli, NeurIPS 2003](https://ece.uwaterloo.ca/~z70wang/publications/nips03.html) | 自然边缘存在 coarse-to-fine 相位可预测性；模糊会破坏该关系 | 任意相位异常都来自神经上采样，而非 JPEG/CFA/resize |
| SPAI | [CVPR 2025 官方论文](https://openaccess.thecvf.com/content/CVPR2025/html/Karageorgiou_Any-Resolution_AI-Generated_Image_Detection_by_Spectral_Learning_CVPR_2025_paper.html) | masked spectral reconstruction 和 native-resolution patch context 有价值 | 完整 SPAI 是 strict Real-Only：其最终 SRS/SCV/SCA/MLP 用 180k fake + 180k real BCE 训练 |
| 条件 real likelihood | [CLIDE, WACV 2026](https://openaccess.thecvf.com/content/WACV2026/html/Betser_General_and_Domain-Specific_Zero-shot_Detection_of_Generated_Images_via_Conditional_WACV_2026_paper.html) | 全局 real likelihood 会被语义域偏移支配；局部/条件真实参考能改善 domain-specific 结果 | 可以用 Chameleon real 做邻域适配后仍称完全 target-unadapted zero-shot |
| 物理采样旁证 | [RAW–RGB Alignment, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Zero-shot_Detection_of_AI-Generated_Image_via_RAW-RGB_Alignment_CVPR_2026_paper.pdf) | 真实相机的 RAW–ISP 形成过程是比“生成器一定丢高频”更清楚的 Real-Only 来源定义 | 所有网页真实图仍保留可识别 RAW 痕迹，或该物理路线等同于 Nyquist-surrogate |

## 关键可证伪命题

### 不能冻结的强命题

> 生成图经过 U-Net 上下采样，因此根据 Nyquist 定理，最终像素一定存在一个固定的频域损失，可以无条件检测。

反例链：完美重建滤波器组、U-Net skip、后续非线性生成新频率、StyleGAN3 的 alias-free 设计、以及完全不采用经典卷积 U-Net 的 DiT。

### 可以冻结的弱而有力命题

> 某些生成管线的多尺度合成，会使最终图像的局部 polyphase/null-space innovation 条件联合分布偏离真实采样链形成的自然图像条件分布。

它是统计假设而非定理保证，但满足：可由 real-only 学习、能通过 MTF/JPEG 负对照证伪、且不要求固定峰或固定相位原点。

## 与本项目负结果的对应

| 已做路线 | 结果 | 文献后的解释 | 后续处置 |
|---|---:|---|---|
| Nyquist surrogate v1 | GenImage Macro 0.7527，min 0.5812 | 有检测信号，但可能是通用低通 | 保留为基线，不宣称机制成立 |
| v2 sampling-specificity | Gaussian blur 比 down-up 更强，margin -0.0519 | 当前方向主要是 sharpness/low-pass，而非格点 alias | 必须引入 MTF-matched blur contrast |
| 全局 polyphase/phase discrepancy | 约 0.54，s=8 又与 JPEG 混杂 | 全局平均抹掉局部联合结构；固定 8 周期受 codec 干扰 | 停止全局周期/相位汇总 |
| test-time 再 down-up response | GenImage 0.5167 | 主动响应不等于历史生成机制 | 停止二次主动响应 |
| CMI dependency strength | real pair-AUC 0.9221，GenImage 0.4544 | “能预测条件依赖”不等于 fake 会降低依赖强度 | 改为观测值的条件伪似然/typicality |
| factor-2/4 二维非负锥 | GenImage 0.7512 | 仅扩大低维方向已饱和 | 不再调锥权重 |

## 检索结论

最高价值的新信息不是“多加一种频谱特征”，而是三个结构性改变：

1. 从全局能量转向局部、全相位、置换不变的 polyphase 联合几何；
2. 从条件均值误差转向 range/null innovation 的重尾条件伪似然；
3. 以 MTF-matched blur 作为机制负对照，将通用低通 nuisance 与采样格点效应分离。

