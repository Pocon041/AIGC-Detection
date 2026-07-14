import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from config import (IMG_SIZE, PATCH_SIZE, N_PATCHES, BACKBONE_NAME, BACKBONE_DIM,
                    BACKBONE_WEIGHTS, BACKBONE_LAYERS,
                    BLUR_SIGMAS, BLUR_KERNEL, MASK_RATIO, TARGET_BAND,
                    DECODER_EMBED_DIM, DECODER_DEPTH, DECODER_HEADS, MLP_RATIO,
                    N_STABILITY_MASKS)


# ==================== Transformer 组件 ====================

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5
        self.qkv  = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = MultiHeadSelfAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ==================== 多尺度频率分解 ====================

class FreqDecompose(nn.Module):
    """
    多尺度高斯频率分解：将图像分为 L_0 + B_1 + B_2 + B_3。

    L_0 = blur(x, sigma_0)                          # 极低频
    B_1 = blur(x, sigma_1) - blur(x, sigma_0)       # 低中频（轮廓/边缘）
    B_2 = blur(x, sigma_2) - blur(x, sigma_1)       # 中高频（纹理）
    B_3 = x - blur(x, sigma_2)                      # 高频（微纹理/噪声）
    """

    def __init__(self, sigmas=BLUR_SIGMAS, kernel_size=BLUR_KERNEL):
        super().__init__()
        self.pad = kernel_size // 2
        for i, sigma in enumerate(sigmas):
            kernel = self._build_kernel(sigma, kernel_size)
            self.register_buffer(f"_kernel_{i}", kernel)

    @staticmethod
    def _build_kernel(sigma: float, kernel_size: int) -> torch.Tensor:
        x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
        gauss = gauss / gauss.sum()
        k2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)
        k2d = k2d.unsqueeze(0).unsqueeze(0)
        return k2d.expand(3, 1, kernel_size, kernel_size).contiguous()

    def _blur(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        kernel = getattr(self, f"_kernel_{idx}")
        return F.conv2d(x, kernel, padding=self.pad, groups=3)

    def forward(self, x: torch.Tensor):
        """
        x: (B, 3, H, W)
        返回: (L_0, B_1, B_2, B_3)，每个形状 (B, 3, H, W)
        """
        blur_0 = self._blur(x, 0)   # sigma=8
        blur_1 = self._blur(x, 1)   # sigma=4
        blur_2 = self._blur(x, 2)   # sigma=2

        L_0 = blur_0
        B_1 = blur_1 - blur_0
        B_2 = blur_2 - blur_1
        B_3 = x - blur_2
        return L_0, B_1, B_2, B_3


# ==================== 冻结 Backbone ====================

class Backbone(nn.Module):
    """
    冻结的预训练 ViT，用作特征提取器。
    输出: (B, N_patches, D) patch tokens（不含 CLS）。
    """

    def __init__(self):
        super().__init__()
        if BACKBONE_WEIGHTS is not None:
            # 离线加载：先建空模型，再载入本地权重
            self.model = timm.create_model(
                BACKBONE_NAME,
                pretrained=False,
                num_classes=0,
            )
            state = torch.load(BACKBONE_WEIGHTS, map_location="cpu")
            self.model.load_state_dict(state, strict=True)
            print(f"Backbone 从本地加载: {BACKBONE_WEIGHTS}")
        else:
            self.model = timm.create_model(
                BACKBONE_NAME,
                pretrained=True,
                num_classes=0,
            )
            print(f"Backbone 从 HuggingFace 下载: {BACKBONE_NAME}")
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        self.embed_dim = BACKBONE_DIM
        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        self._n_prefix = n_prefix

        # 注册中间层特征钩子
        self._feature_layers = BACKBONE_LAYERS
        self._intermediate = {}
        for idx in self._feature_layers:
            self.model.blocks[idx].register_forward_hook(self._make_hook(idx))

    def _make_hook(self, idx: int):
        def hook(module, input, output):
            self._intermediate[idx] = output
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model.forward_features(x)     # (B, N_prefix + N, D)
        if self._n_prefix > 0:
            features = features[:, self._n_prefix:]    # 去掉 CLS 等前缀 token
        return features

    @torch.no_grad()
    def forward_multiscale(self, x: torch.Tensor):
        """
        提取多层 DINOv3 特征。
        返回: (final_features, {layer_idx: features})  均已去掉 CLS 前缀。
        """
        self._intermediate = {}
        features = self.model.forward_features(x)
        if self._n_prefix > 0:
            features = features[:, self._n_prefix:]
        multi = {}
        for idx in self._feature_layers:
            feat = self._intermediate[idx]
            if self._n_prefix > 0:
                feat = feat[:, self._n_prefix:]
            multi[idx] = feat
        return features, multi

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self


# ==================== 轻量 Decoder（信号 A 训练） ====================

class LightDecoder(nn.Module):
    """
    接收 Backbone 的条件特征（频率 mask 后的图像），预测原始图像的 Backbone 特征。
    masked 位置用可学习 mask_token 替换。
    """

    def __init__(self):
        super().__init__()
        self.proj_in   = nn.Linear(BACKBONE_DIM, DECODER_EMBED_DIM)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DECODER_EMBED_DIM))
        self.pos_embed  = nn.Parameter(torch.zeros(1, N_PATCHES, DECODER_EMBED_DIM))

        self.blocks = nn.ModuleList([
            TransformerBlock(DECODER_EMBED_DIM, DECODER_HEADS, MLP_RATIO)
            for _ in range(DECODER_DEPTH)
        ])
        self.norm     = nn.LayerNorm(DECODER_EMBED_DIM)
        self.proj_out = nn.Linear(DECODER_EMBED_DIM, BACKBONE_DIM)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed,  std=0.02)
        nn.init.trunc_normal_(self.mask_token,  std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, cond_feat: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        cond_feat : (B, N, D_backbone) 来自频率 mask 图像的 Backbone 特征
        mask      : (B, N) bool, True = 被频率 mask 的位置
        返回      : (B, N, D_backbone) 预测特征
        """
        x = self.proj_in(cond_feat)                        # (B, N, d_dec)
        mask_float = mask.unsqueeze(-1).float()            # (B, N, 1)
        x = x * (1.0 - mask_float) + self.mask_token * mask_float
        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.proj_out(x)                            # (B, N, D_backbone)


# ==================== FreqProbe 主模型 ====================

class FreqProbe(nn.Module):
    """
    FreqProbe: 多尺度频率扰动 + 预训练 Backbone 特征空间探测。

    训练: 只训练 LightDecoder（信号 A），Backbone 冻结。
    评估: 提取四个检测信号 A/B/C/D。
    """

    def __init__(self):
        super().__init__()
        self.freq_decompose = FreqDecompose()
        self.backbone       = Backbone()
        self.decoder         = LightDecoder()
        self.n_patches       = N_PATCHES

    # ---------- 工具方法 ----------

    @staticmethod
    def _random_mask(B: int, N: int, ratio: float,
                     device: torch.device) -> torch.Tensor:
        n_masked = int(N * ratio)
        noise = torch.rand(B, N, device=device)
        ids   = torch.argsort(noise, dim=1)
        mask  = torch.zeros(B, N, dtype=torch.bool, device=device)
        mask.scatter_(1, ids[:, :n_masked], True)
        return mask

    def _band_spatial_mask(self, band: torch.Tensor,
                           mask: torch.Tensor) -> torch.Tensor:
        """
        将 patch 级 mask 扩展到像素级，对频段做 patch 级擦除。
        band : (B, 3, H, W)
        mask : (B, N) bool
        返回 : (B, 3, H, W)  被 mask 的 patch 区域置零后的频段
        """
        B = band.shape[0]
        P = PATCH_SIZE
        h = w = IMG_SIZE // P
        mask_2d = mask.float().reshape(B, 1, h, w)                          # (B, 1, h, w)
        mask_px = F.interpolate(mask_2d, size=(IMG_SIZE, IMG_SIZE),
                                mode="nearest")                              # (B, 1, H, W)
        return band * mask_px

    # ---------- 训练 forward ----------

    def forward_train(self, x: torch.Tensor,
                      mask_ratio: float = MASK_RATIO,
                      mask=None,
                      target_band_idx: int = TARGET_BAND):
        """
        训练步：在 masked patch 位置移除指定频段，用 Decoder 预测原始特征。

        x               : (B, 3, H, W)  ImageNet 归一化
        target_band_idx : 0=B_1, 1=B_2, 2=B_3
        返回            : (F_pred, F_target, mask)
        """
        B = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[target_band_idx]

        if mask is None:
            mask = self._random_mask(B, self.n_patches, mask_ratio, x.device)

        band_removed = self._band_spatial_mask(target_band, mask)   # (B, 3, H, W)
        x_masked = x - band_removed                                 # 频率 mask 后的图像

        with torch.no_grad():
            F_target = self.backbone(x)            # (B, N, D)
            F_cond   = self.backbone(x_masked)     # (B, N, D)

        F_pred = self.decoder(F_cond, mask)         # (B, N, D)
        return F_pred, F_target, mask

    # ---------- 信号 A：Feature-Level Frequency NLL ----------

    @torch.no_grad()
    def compute_signal_a(self, x: torch.Tensor,
                         n_masks: int = 1,
                         target_band_idx: int = TARGET_BAND) -> torch.Tensor:
        """
        信号 A: masked patch 位置的特征预测误差均值。
        返回 (B,)
        """
        B = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[target_band_idx]

        F_target = self.backbone(x)
        accum = torch.zeros(B, device=x.device)

        for _ in range(n_masks):
            mask = self._random_mask(B, self.n_patches, MASK_RATIO, x.device)
            band_removed = self._band_spatial_mask(target_band, mask)
            x_masked = x - band_removed
            F_cond = self.backbone(x_masked)
            F_pred = self.decoder(F_cond, mask)

            diff_sq = (F_pred - F_target).pow(2).mean(dim=-1)   # (B, N)
            for b in range(B):
                accum[b] += diff_sq[b, mask[b]].mean()

        return accum / n_masks

    # ---------- 信号 B：Frequency Perturbation Response Profile ----------

    @torch.no_grad()
    def compute_signal_b(self, x: torch.Tensor) -> torch.Tensor:
        """
        信号 B: 分别去掉 B_1/B_2/B_3 后 Backbone 特征与原图特征的余弦距离。
        返回 (B, 3)
        """
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        F_orig = self.backbone(x)
        F_orig_g = F.normalize(F_orig.mean(dim=1), dim=-1)       # (B, D)

        distances = []
        for band in [B_1, B_2, B_3]:
            x_pert = x - band
            F_pert = self.backbone(x_pert)
            F_pert_g = F.normalize(F_pert.mean(dim=1), dim=-1)
            cos_dist = 1.0 - (F_orig_g * F_pert_g).sum(dim=-1)  # (B,)
            distances.append(cos_dist)

        return torch.stack(distances, dim=-1)                     # (B, 3)

    # ---------- 信号 C：Multi-Mask Feature Stability ----------

    @torch.no_grad()
    def compute_signal_c(self, x: torch.Tensor,
                         n_masks: int = N_STABILITY_MASKS) -> torch.Tensor:
        """
        信号 C: 多次频率 mask 下 Backbone 全局特征的方差。
        返回 (B,)
        """
        B = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        target_band = B_2   # 默认对 B_2 做 mask

        feat_list = []
        for _ in range(n_masks):
            mask = self._random_mask(B, self.n_patches, MASK_RATIO, x.device)
            band_removed = self._band_spatial_mask(target_band, mask)
            x_masked = x - band_removed
            F_masked = self.backbone(x_masked)
            F_global = F_masked.mean(dim=1)                       # (B, D)
            feat_list.append(F_global)

        feat_stack = torch.stack(feat_list, dim=1)                 # (B, K, D)
        variance = feat_stack.var(dim=1).mean(dim=-1)              # (B,)
        return variance

    # ---------- 信号 D：Cross-Scale Statistical Consistency ----------

    @torch.no_grad()
    def compute_signal_d(self, x: torch.Tensor) -> torch.Tensor:
        """
        信号 D: 相邻频段 patch 级能量的 Pearson 相关系数。
        返回 (B, 2)  [corr(B_1,B_2), corr(B_2,B_3)]
        """
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]

        P = PATCH_SIZE
        h = w = IMG_SIZE // P
        correlations = []

        for i in range(len(bands) - 1):
            bi = bands[i]
            bj = bands[i + 1]
            # patch 级能量: (B, N)
            ei = bi.reshape(-1, 3, h, P, w, P).permute(0, 2, 4, 1, 3, 5)
            ei = ei.reshape(-1, h * w, 3 * P * P).pow(2).mean(dim=-1)
            ej = bj.reshape(-1, 3, h, P, w, P).permute(0, 2, 4, 1, 3, 5)
            ej = ej.reshape(-1, h * w, 3 * P * P).pow(2).mean(dim=-1)

            ei_c = ei - ei.mean(dim=-1, keepdim=True)
            ej_c = ej - ej.mean(dim=-1, keepdim=True)

            num = (ei_c * ej_c).sum(dim=-1)
            den = (ei_c.pow(2).sum(dim=-1).sqrt()
                   * ej_c.pow(2).sum(dim=-1).sqrt()).clamp(min=1e-8)
            correlations.append(num / den)

        return torch.stack(correlations, dim=-1)                   # (B, 2)

    # ---------- 高效合并版：一次性计算全部信号 ----------

    @torch.no_grad()
    def compute_all_signals_batched(self, x: torch.Tensor,
                                    n_masks: int = N_STABILITY_MASKS) -> dict:
        """
        将多次 Backbone 前向合并为少量 mega-batch 调用，大幅提升 GPU 利用率。
        使用多层 DINOv3 特征 + Patch 级统计增强 Signal B。

        Backbone 调用次数: 1(orig multiscale) + 1(3 pert multiscale) + 1(n masked) = 3 次

        返回:
          "A"   : (B,)     特征预测 MSE
          "B_d" : (B, 3)   深层全局余弦距离（3 频段）
          "B_s" : (B, 3)   浅层全局余弦距离（3 频段）
          "B_p" : (B, 6)   深层 Patch 级统计（3 频段 x [max, std]）
          "C"   : (B,)     多 mask 特征方差
          "D"   : (B, 2)   跨尺度一致性
        """
        BS = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[TARGET_BAND]

        shallow_idx = BACKBONE_LAYERS[0]   # layer 4
        deep_idx    = BACKBONE_LAYERS[-1]  # layer 12

        # ---- 1. F_orig 多层（A / B / C 共享）----
        F_orig, F_orig_multi = self.backbone.forward_multiscale(x)  # final + 多层

        # ---- 2. 信号 B 增强：多层 + Patch 级 ----
        x_perts = torch.cat([x - band for band in bands], dim=0)   # (3B, 3, H, W)
        _, F_perts_multi = self.backbone.forward_multiscale(x_perts)

        # 2a. 深层全局余弦距离: B_d (B, 3)
        F_orig_deep_g = F.normalize(F_orig_multi[deep_idx].mean(dim=1), dim=-1)
        F_perts_deep  = F_perts_multi[deep_idx].chunk(3, dim=0)
        bd_cols = []
        for F_pert in F_perts_deep:
            F_pert_g = F.normalize(F_pert.mean(dim=1), dim=-1)
            bd_cols.append(1.0 - (F_orig_deep_g * F_pert_g).sum(dim=-1))
        sig_bd = torch.stack(bd_cols, dim=-1)                       # (B, 3)

        # 2b. 浅层全局余弦距离: B_s (B, 3)
        F_orig_shallow_g = F.normalize(F_orig_multi[shallow_idx].mean(dim=1), dim=-1)
        F_perts_shallow  = F_perts_multi[shallow_idx].chunk(3, dim=0)
        bs_cols = []
        for F_pert in F_perts_shallow:
            F_pert_g = F.normalize(F_pert.mean(dim=1), dim=-1)
            bs_cols.append(1.0 - (F_orig_shallow_g * F_pert_g).sum(dim=-1))
        sig_bs = torch.stack(bs_cols, dim=-1)                       # (B, 3)

        # 2c. 深层 Patch 级统计: B_p (B, 6) = 3 频段 x [max, std]
        F_orig_deep = F_orig_multi[deep_idx]                        # (B, N, D)
        bp_cols = []
        for F_pert in F_perts_deep:
            patch_mse = (F_orig_deep - F_pert).pow(2).mean(dim=-1)  # (B, N)
            bp_cols.append(patch_mse.max(dim=-1).values)            # max (B,)
            bp_cols.append(patch_mse.std(dim=-1))                   # std (B,)
        sig_bp = torch.stack(bp_cols, dim=-1)                       # (B, 6)

        # 2d. 跨层扰动一致性: X (B, 3)
        # 每个频段：浅/深层 patch 级响应幅度的 Pearson 相关
        F_orig_shallow = F_orig_multi[shallow_idx]                    # (B, N, D)
        x_cols = []
        for F_pert_s, F_pert_d in zip(F_perts_shallow, F_perts_deep):
            delta_s = (F_orig_shallow - F_pert_s).pow(2).mean(dim=-1)  # (B, N)
            delta_d = (F_orig_deep - F_pert_d).pow(2).mean(dim=-1)     # (B, N)
            ds_c = delta_s - delta_s.mean(dim=-1, keepdim=True)
            dd_c = delta_d - delta_d.mean(dim=-1, keepdim=True)
            num = (ds_c * dd_c).sum(dim=-1)
            den = (ds_c.pow(2).sum(dim=-1).sqrt()
                   * dd_c.pow(2).sum(dim=-1).sqrt()).clamp(min=1e-8)
            x_cols.append(num / den)
        sig_x = torch.stack(x_cols, dim=-1)                          # (B, 3)

        # ---- 3. 信号 A + C：n_masks masked（只需深层）----
        masks_list = [
            self._random_mask(BS, self.n_patches, MASK_RATIO, x.device)
            for _ in range(n_masks)
        ]
        x_masked_all = torch.cat(
            [x - self._band_spatial_mask(target_band, m) for m in masks_list],
            dim=0,
        )                                                           # (n*B, 3, H, W)
        F_masked_all = self.backbone(x_masked_all)                  # (n*B, N, D)
        F_cond_list  = F_masked_all.chunk(n_masks, dim=0)           # n x (B, N, D)

        # 信号 A：vectorized masked MSE
        sig_a = torch.zeros(BS, device=x.device)
        F_global_list = []
        for F_cond, mask in zip(F_cond_list, masks_list):
            F_pred   = self.decoder(F_cond, mask)                   # (B, N, D)
            diff_sq  = (F_pred - F_orig).pow(2).mean(dim=-1)       # (B, N)
            mask_f   = mask.float()                                 # (B, N)
            n_masked = mask_f.sum(dim=-1).clamp(min=1)             # (B,)
            sig_a   += (diff_sq * mask_f).sum(dim=-1) / n_masked
            F_global_list.append(F_cond.mean(dim=1))               # (B, D)
        sig_a = sig_a / n_masks

        # 信号 C：多 mask 下全局特征方差
        feat_stack = torch.stack(F_global_list, dim=1)              # (B, n, D)
        sig_c = feat_stack.var(dim=1).mean(dim=-1)                  # (B,)

        # ---- 4. 信号 D：纯频率计算，无 Backbone ----
        sig_d = self.compute_signal_d(x)

        return {
            "A":   sig_a,    # (B,)
            "B_d": sig_bd,   # (B, 3) 深层全局余弦
            "B_s": sig_bs,   # (B, 3) 浅层全局余弦
            "B_p": sig_bp,   # (B, 6) 深层 Patch 级统计
            "X":   sig_x,    # (B, 3) 跨层扰动一致性
            "C":   sig_c,    # (B,)
            "D":   sig_d,    # (B, 2)
        }
