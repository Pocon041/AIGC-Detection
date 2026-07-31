# LPICS P0 结果与失败归因

## 冻结结论

LPICS P0 在 720 张、五来源、全部登记为 real 的图像上完成；运行期间未访问 fake、Chameleon 或 DDA-COCO。结果为 **FAIL**，因此没有解锁 GenImage。

完整机器可读结果见 `outputs/realonly_lpics_p0/real_only_metrics.json`，协议与实现 SHA256 已写入该文件。

## 通过项

- matched multirate 恒等式：`mean(R_p)=B` 与 `sum(A_p)=0` 的最大误差均为 0，门槛为 \(10^{-12}\)；
- 320 张 reference fit 的总体无效率为 0.0322%；
- 全流程最大 stage-subband 无效率为 0.0546%，总体为 0.0248%，数值门槛通过；
- 枚举四个实际 partition origin 后，一像素循环平移的最大分数差为 0，平移门槛通过；
- 每个 band/context direction cell 有 63,540--96,436 个 paired patches，样本数量不是失败原因；
- precision Gram-Schmidt 的最大归一化正交误差为 \(7.2\times10^{-16}\)。

## 失败项

二维 ALR patch shape 在移除 matched-direct nuisance 后的最小 retention 为

\[
0.1275 < 0.25.
\]

部分 cell 的 alias 与 generic low-pass precision cosine 绝对值达到 0.9918，说明两个效应在二维局部 shape 空间中近乎共线。独立 `intervention_gate` 上：

\[
\min_p\operatorname{AUC}(B,R_p)=0.5308,
\]

\[
\min_p\operatorname{AUC}(B,R_p)-D_{LP}=-0.2678,
\]

\[
\frac{\operatorname{median}|S(B)-S(x)|}
{\operatorname{median}|S(R_p)-S(B)|}=14.526,
\]

最小 source-phase paired win 为 0.625。四项均不满足冻结机制门槛。

## 有价值的诊断

登记的 90 维 all-origin shape-quantile Fisher 描述子在同一独立 gate 上几乎完美区分 \(B\) 与 \(R_p\)：最小 phase AUROC 为 0.9986；但它也完美区分 \(x\) 与 \(B\)，generic-LP discriminability 为 1.0。因此结论不是“LPICS 表征没有信息”，而是：

\[
\boxed{
\text{alias 信息存在于更高维局部分布中，但当前方向没有与 direct-term nuisance 解耦。}
}
\]

下一步只批准一个收敛方向：在 90 维 shape descriptor 的 real covariance 白坐标中，显式删除五来源 matched-direct nuisance 子空间，再估计跨 source-phase 共识 alias 方向。若该高维 nuisance-null 版本仍不能通过同一独立机制门槛，则停止 descriptor-level LPICS，转向 SRN-CPL/HIRP，而不是降低 P0 门槛或读取 fake 调参。
