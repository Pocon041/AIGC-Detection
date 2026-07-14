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
        全信号计算。Backbone 调用: 4 次（orig + freq_pert + masked + pixel_pert）。

        返回:
          "B_d"  : (B, 3)  深层全局余弦距离
          "B_s"  : (B, 3)  浅层全局余弦距离
          "A_sp" : (B, 4)  重建误差空间模式（自相关/熵/CV/梯度）
          "B_sp" : (B, 3)  扰动响应空间模式（自相关/熵/CV）
          "N"    : (B, 4)  像素级邻域关系（NPR 启发）
          "R"    : (B, 3)  像素级扰动鲁棒性
          "P"    : (B, 3)  Patch 频率能量分布
          "S"    : (B, 3)  特征空间一致性（邻接余弦）
          "L"    : (B, 3)  Decoder 输入敏感度（loss landscape 曲率）
          "C"    : (B,)    多 mask 特征方差
          "D"    : (B, 2)  跨尺度一致性
        """
        BS = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[TARGET_BAND]

        shallow_idx = BACKBONE_LAYERS[0]   # layer 4
        deep_idx    = BACKBONE_LAYERS[-1]  # layer 12
        P_sz = PATCH_SIZE
        h = w = IMG_SIZE // P_sz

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

        # 2c. 扰动响应空间模式: B_sp (B, 3)
        F_orig_deep = F_orig_multi[deep_idx]                        # (B, N, D)
        F_orig_deep_n = F.normalize(F_orig_deep, dim=-1)
        F_orig_shallow = F_orig_multi[shallow_idx]                  # (B, N, D)
        bsp_autocorrs, bsp_entropies, bsp_cvs = [], [], []
        for F_pert in F_perts_deep:
            d_patch = 1.0 - (F_orig_deep_n * F.normalize(F_pert, dim=-1)).sum(dim=-1)  # (B, N)
            d_2d = d_patch.reshape(BS, h, w)
            # 空间自相关
            d_c = d_2d - d_2d.mean(dim=(1, 2), keepdim=True)
            var_d = d_c.pow(2).mean(dim=(1, 2)).clamp(min=1e-8)
            ch = (d_c[:, :, :-1] * d_c[:, :, 1:]).mean(dim=(1, 2))
            cvert = (d_c[:, :-1, :] * d_c[:, 1:, :]).mean(dim=(1, 2))
            bsp_autocorrs.append((ch + cvert) / (2 * var_d))
            # 熵
            p_d = d_patch / d_patch.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            bsp_entropies.append(-(p_d * torch.log(p_d.clamp(min=1e-12))).sum(dim=-1))
            # CV
            bsp_cvs.append(d_patch.std(dim=-1) / d_patch.mean(dim=-1).clamp(min=1e-8))
        sig_bsp = torch.stack([
            torch.stack(bsp_autocorrs, dim=-1).mean(dim=-1),
            torch.stack(bsp_entropies, dim=-1).mean(dim=-1),
            torch.stack(bsp_cvs, dim=-1).mean(dim=-1),
        ], dim=-1)                                                  # (B, 3)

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

        # 信号 A_sp：重建误差空间模式
        mse_accum  = torch.zeros(BS, self.n_patches, device=x.device)
        mask_accum = torch.zeros(BS, self.n_patches, device=x.device)
        F_global_list = []
        for F_cond, mask in zip(F_cond_list, masks_list):
            F_pred  = self.decoder(F_cond, mask)                   # (B, N, D)
            diff_sq = (F_pred - F_orig).pow(2).mean(dim=-1)        # (B, N)
            mask_f  = mask.float()                                 # (B, N)
            mse_accum  += diff_sq * mask_f
            mask_accum += mask_f
            F_global_list.append(F_cond.mean(dim=1))               # (B, D)
        mse_map = mse_accum / mask_accum.clamp(min=1)              # (B, N)
        err_2d = mse_map.reshape(BS, h, w)                         # (B, h, w)
        # A_sp1: 空间自相关
        err_c = err_2d - err_2d.mean(dim=(1, 2), keepdim=True)
        var_e = err_c.pow(2).mean(dim=(1, 2)).clamp(min=1e-8)
        ach = (err_c[:, :, :-1] * err_c[:, :, 1:]).mean(dim=(1, 2))
        acv = (err_c[:, :-1, :] * err_c[:, 1:, :]).mean(dim=(1, 2))
        asp_autocorr = (ach + acv) / (2 * var_e)                   # (B,)
        # A_sp2: 误差分布熵
        p_e = mse_map / mse_map.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        asp_entropy = -(p_e * torch.log(p_e.clamp(min=1e-12))).sum(dim=-1)  # (B,)
        # A_sp3: 误差 CV
        asp_cv = mse_map.std(dim=-1) / mse_map.mean(dim=-1).clamp(min=1e-8)  # (B,)
        # A_sp4: 空间梯度幅度
        gh = (err_2d[:, :, 1:] - err_2d[:, :, :-1]).abs().mean(dim=(1, 2))
        gv = (err_2d[:, 1:, :] - err_2d[:, :-1, :]).abs().mean(dim=(1, 2))
        asp_grad = (gh + gv) / 2                                   # (B,)
        sig_asp = torch.stack([asp_autocorr, asp_entropy,
                               asp_cv, asp_grad], dim=-1)          # (B, 4)

        # 信号 C：多 mask 下全局特征方差
        feat_stack = torch.stack(F_global_list, dim=1)              # (B, n, D)
        sig_c = feat_stack.var(dim=1).mean(dim=-1)                  # (B,)

        # ---- 信号 L：Decoder 输入敏感度（loss landscape 局部曲率）----
        # 对 decoder 输入加多次微小扰动，观察输出变化幅度
        # 真实图: decoder 在平坦区域，输出稳定
        # 生成图: decoder 在陡峭区域，输出剧烈变化
        N_PERT_L = 5
        EPS_L = 0.02
        F_ref  = F_cond_list[0]                                    # (B, N, D)
        m_ref  = masks_list[0]                                     # (B, N)
        F_base = self.decoder(F_ref, m_ref)                        # (B, N, D)
        F_noisy = torch.cat([
            F_ref + torch.randn_like(F_ref) * EPS_L
            for _ in range(N_PERT_L)
        ], dim=0)                                                  # (5B, N, D)
        m_rep = m_ref.repeat(N_PERT_L, 1)                         # (5B, N)
        F_pred_noisy = self.decoder(F_noisy, m_rep)                # (5B, N, D)
        diffs_l = [
            (fp - F_base).pow(2).mean(dim=-1)                      # (B, N)
            for fp in F_pred_noisy.chunk(N_PERT_L, dim=0)
        ]
        diffs_l = torch.stack(diffs_l, dim=0)                      # (5, B, N)
        sens_per_patch = diffs_l.mean(dim=0)                       # (B, N)
        # L1: 平均敏感度
        l_mean = sens_per_patch.mean(dim=-1)                       # (B,)
        # L2: 最敏感 patch
        l_max  = sens_per_patch.max(dim=-1).values                 # (B,)
        # L3: 敏感度空间异质性 (CV)
        l_cv   = sens_per_patch.std(dim=-1) / l_mean.clamp(min=1e-8)  # (B,)
        sig_l  = torch.stack([l_mean, l_max, l_cv], dim=-1)        # (B, 3)

        # ---- 4. 信号 D：纯频率计算，无 Backbone ----
        sig_d = self.compute_signal_d(x)

        # ---- 5. 信号 N：像素级邻域关系分析（NPR 启发）----
        # Laplacian 高通: 4*pixel - sum(4-neighbors)
        lap_k = torch.tensor([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]],
                             dtype=x.dtype, device=x.device).reshape(1, 1, 3, 3)
        lap_k = lap_k.expand(3, 1, 3, 3)
        residual = F.conv2d(x, lap_k, padding=1, groups=3)          # (B, 3, H, W)

        r_patches = residual.reshape(BS, 3, h, P_sz, w, P_sz)
        r_patches = r_patches.permute(0, 2, 4, 1, 3, 5).reshape(BS, h * w, 3 * P_sz * P_sz)
        patch_var = r_patches.var(dim=-1)                            # (B, N)
        n_mean_var = patch_var.mean(dim=-1)                          # (B,)
        n_std_var  = patch_var.std(dim=-1)                           # (B,)

        # 水平/垂直 lag-1 自相关
        r_mean = residual.mean(dim=(2, 3), keepdim=True)
        r_c = residual - r_mean
        var_r = r_c.pow(2).mean(dim=(2, 3))                         # (B, 3)
        corr_h = (r_c[:, :, :, :-1] * r_c[:, :, :, 1:]).mean(dim=(2, 3))  # (B, 3)
        corr_v = (r_c[:, :, 1:, :] * r_c[:, :, :-1, :]).mean(dim=(2, 3))  # (B, 3)
        autocorr_h = (corr_h / (var_r + 1e-8)).mean(dim=1)          # (B,)
        autocorr_v = (corr_v / (var_r + 1e-8)).mean(dim=1)          # (B,)

        sig_n = torch.stack([n_mean_var, n_std_var,
                             autocorr_h, autocorr_v], dim=-1)       # (B, 4)

        # ---- 6. 信号 R：像素级扰动鲁棒性 ----
        # R1: 高斯噪声
        x_noise = x + torch.randn_like(x) * 0.1
        # R2: 轻微高斯模糊 (sigma=0.5, kernel=5)
        coords_r = torch.arange(5, device=x.device, dtype=x.dtype) - 2.0
        g1d = torch.exp(-coords_r.pow(2) / 0.5)                    # 2*0.5^2=0.5
        g1d = g1d / g1d.sum()
        g_h = g1d.reshape(1, 1, 1, 5).expand(3, 1, 1, 5)
        g_v = g1d.reshape(1, 1, 5, 1).expand(3, 1, 5, 1)
        x_blur_r = F.conv2d(
            F.conv2d(x, g_h, padding=(0, 2), groups=3),
            g_v, padding=(2, 0), groups=3)
        # R3: 轻微锐化 (unsharp mask)
        x_sharp = 2.0 * x - x_blur_r

        x_r_all = torch.cat([x_noise, x_blur_r, x_sharp], dim=0)   # (3B, 3, H, W)
        _, F_r_multi = self.backbone.forward_multiscale(x_r_all)
        F_r_shallow = F_r_multi[shallow_idx].chunk(3, dim=0)
        r_cols = []
        for F_r_s in F_r_shallow:
            F_r_g = F.normalize(F_r_s.mean(dim=1), dim=-1)
            r_cols.append(1.0 - (F_orig_shallow_g * F_r_g).sum(dim=-1))
        sig_r = torch.stack(r_cols, dim=-1)                         # (B, 3)

        # ---- 7. 信号 P：Patch 频率能量分布（变异系数）----
        p_cols = []
        for band in bands:
            b_pat = band.reshape(BS, 3, h, P_sz, w, P_sz)
            b_pat = b_pat.permute(0, 2, 4, 1, 3, 5).reshape(BS, h * w, 3 * P_sz * P_sz)
            energy = b_pat.pow(2).mean(dim=-1)                      # (B, N)
            cv = energy.std(dim=-1) / (energy.mean(dim=-1) + 1e-8)  # (B,)
            p_cols.append(cv)
        sig_p = torch.stack(p_cols, dim=-1)                         # (B, 3)

        # ---- 8. 信号 S：特征空间一致性（浅层邻接 patch 余弦）----
        F_2d = F_orig_shallow.reshape(BS, h, w, -1)                # (B, 16, 16, D)
        F_2d_n = F.normalize(F_2d, dim=-1)
        sim_h = (F_2d_n[:, :, :-1] * F_2d_n[:, :, 1:]).sum(-1)    # (B, 16, 15)
        sim_v = (F_2d_n[:, :-1] * F_2d_n[:, 1:]).sum(-1)           # (B, 15, 16)
        all_sim = torch.cat([sim_h.reshape(BS, -1),
                             sim_v.reshape(BS, -1)], dim=1)        # (B, 480)
        s_mean = all_sim.mean(dim=1)                                # (B,)
        s_std  = all_sim.std(dim=1)                                 # (B,)
        pnorms = F_orig_shallow.norm(dim=-1)                        # (B, N)
        s_cv = pnorms.std(dim=1) / pnorms.mean(dim=1).clamp(min=1e-8)
        sig_s = torch.stack([s_mean, s_std, s_cv], dim=-1)         # (B, 3)

        return {
            "B_d":  sig_bd,   # (B, 3) 深层全局余弦
            "B_s":  sig_bs,   # (B, 3) 浅层全局余弦
            "A_sp": sig_asp,  # (B, 4) 重建误差空间模式
            "B_sp": sig_bsp,  # (B, 3) 扰动响应空间模式
            "N":    sig_n,    # (B, 4) 像素级邻域关系
            "R":    sig_r,    # (B, 3) 像素级扰动鲁棒性
            "P":    sig_p,    # (B, 3) Patch 频率能量分布
            "S":    sig_s,    # (B, 3) 特征空间一致性
            "L":    sig_l,    # (B, 3) Decoder 输入敏感度
            "C":    sig_c,    # (B,)
            "D":    sig_d,    # (B, 2)
        }
