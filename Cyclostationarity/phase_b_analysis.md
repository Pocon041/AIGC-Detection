# Phase B Stage-frequency mapping 审计

## 结论

冻结映射门槛通过，因此可以设计 Phase C acute anti-aliasing 干预。但这
只说明一个代表性 Stable Diffusion VAE 的若干 stage 对预设输出频率具有
稳定局部响应，不等于这些 stage 造成了 GenImage-Tiny 中的检测信号。

## FP16 主实验

四个真实图 posterior latent、每个 stage 四个通道/位置/方向/相位探针、
三档中心差分强度的运行耗时约 31.6 秒。稳定映射为：

- `up_blocks.1`：`sep16_anti`、`sep16_y`；
- `up_blocks.2`：`sep16_y`、`sep32_y`；
- `up_blocks.3`：`sep8_y`。

这些 stage 的最小跨 epsilon 响应图相关性分别为 0.9443、0.9283 和
0.9985。`mid_block` 与 `up_blocks.0` 未通过。

## FP32 数值复现

由于 \(10^{-3}\mathrm{RMS}(h)\) 接近 FP16 的量化分辨率，在读取 FP32
结果前冻结了数值复现规则：后续只接受 FP16 与 FP32 在同一 stage 的
架构频率交集。

FP32 中三个主映射完全复现：

- `up_blocks.1`：保留 `sep16_anti`、`sep16_y`，最小相关性 0.9982；
- `up_blocks.2`：保留 `sep16_y`、`sep32_y`，最小相关性 0.9994；
- `up_blocks.3`：保留 `sep8_y`，最小相关性 1.0000。

FP32 额外得到 `mid_block→sep8_y` 和 `up_blocks.3→sep4`，但它们没有
在 FP16 主实验中通过，因此不进入 Phase C 的预注册 target。

## 科学边界

结果呈现明显的 `y` 方向偏好，而且 stage 与 separation 并非干净的一一
倍频关系：`up_blocks.1` 和 `up_blocks.2` 都响应 separation 16，
`up_blocks.3` 则稳定响应 separation 8。因此目前证据是“局部、方向性、
重叠的 stage-frequency family”，不是理想化的 dyadic decoder 指纹。

Phase C 必须逐 stage 使用上面的确认交集作为 target，并继续使用冻结的
matched-control bank。只有 acute AA 对对应 target 的抑制显著大于 control，
且 Holm 校正后仍成立，才能声称 stage-specific frequency selectivity。
