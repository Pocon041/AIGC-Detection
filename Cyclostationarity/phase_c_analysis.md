# Phase C 最终审计

## 决策

\[
\boxed{\text{NO-GO}}
\]

两个预注册 upsampler 均未通过冻结门槛。因此不授权 matched-trained
decoder，Polyphase MAE 继续冻结。

## 实验有效性

- Phase B 使用过的四个 mapping latent 已排除。
- 24 个独立 discovery latent 只用于 robust normalization、共同滤波
  强度和 PSD-matched output control。
- 48 个 intervention-test latent 只用于最终配对检验。
- 干预位于 nearest interpolation 之后、learned convolution 之前。
- 采用 reflection padding、逐通道单位增益 3×3 binomial filter。
- discovery 集选择了允许的最强强度 \(\lambda=1\)。

最强滤波仍满足预设质量门槛：test 集中 up1 的中位 PSNR/LPIPS 为
31.23 dB/0.0394，up2 为 35.81 dB/0.0184。因此结果失败不是因为质量
门槛否决，也不能简单归因于干预过弱。

## 主结果

### up1

- target drop 中位数：−0.054；
- matched-control drop 中位数：−0.028；
- \(\Delta_{\mathrm{sel}}\) 中位数：−0.025；
- 95% bootstrap CI：[−0.065, +0.038]；
- Holm-adjusted \(p=0.834\)；
- 正选择性 latent：41.7%；
- stage−PSD-control CI：[−0.067, +0.040]。

方向与预注册假设相反，且所有主要统计门槛失败。

### up2

- target drop 中位数：−0.100；
- matched-control drop 中位数：−0.096；
- \(\Delta_{\mathrm{sel}}\) 中位数：+0.026；
- 95% bootstrap CI：[−0.044, +0.060]；
- Holm-adjusted \(p=0.385\)；
- 正选择性 latent：60.4%；
- stage−PSD-control CI：[−0.052, +0.073]。

up2 只有很弱的正向趋势；区间跨零，校正检验不成立，也不能与
PSD-matched output control 区分。这里的 target/control drop 与
\(\Delta_{\mathrm{sel}}\) 均分别取配对分布的中位数，因此
\(\operatorname{median}(a-b)\) 不必等于
\(\operatorname{median}(a)-\operatorname{median}(b)\)。

## 可以与不能得出的结论

当前结果支持：

> 在这一代表性 Stable Diffusion VAE、这一预注册 anti-imaging
> intervention 和独立 latent pilot 中，急性抑制真实上采样路径没有可靠、
> 选择性地削弱 Phase B 预映射的 separation-16 循环响应。

当前结果不证明所有 decoder 都不存在循环机制，也不能排除小于本 pilot
检验能力的效应。但按照预先冻结的 Go/No-Go 规则，本研究主线应在此停止，
而不是根据 up2 的弱趋势增加样本、改 target、换 kernel 或转向次要
`sep32/up3/all-stage` 结果。
