"""
FreqProbe 模型 - 多域退化轨迹分析 (Multi-Domain Degradation Trajectory, MDDT)

核心思想:
  自然图像在多种受控退化下表现出一致的、物理合理的鲁棒性指纹。
  AI 生成图像由于非物理的频率耦合和缺乏传感器噪声基底，
  其退化响应指纹偏离自然图像流形。

退化探测类型:
  1. 频段移除 (freq):  去掉 B_1/B_2/B_3 后的特征变化 (3x2=6D)
  2. JPEG 压缩 (jpeg): JPEG 有损压缩后的特征偏移 (2D)
  3. 高斯模糊 (blur):  模糊后的特征偏移 (2D)
  4. 降采样-升采样 (resize): 缩小再放大后的特征偏移 (2D)
  5. 多尺度噪声 (noise_0.01/0.02/0.05/0.10): 4 种强度噪声后的特征偏移 (4x2=8D)

每个退化产生两种距离度量:
  cosine_dist: 1 - cos_sim(F_orig, F_degraded)
  l2_dist:     ||F_orig - F_degraded||_2

总计: 6 + 2 + 2 + 2 + 8 = 20 维退化响应指纹
      + decoder 残差 2 维 + C 标量 1 维 = 23 维
"""

import io
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
import torchvision.transforms.functional as TF

from config import (IMG_SIZE, PATCH_SIZE, N_PATCHES, BACKBONE_NAME, BACKBONE_DIM,
                    BACKBONE_WEIGHTS, BACKBONE_LAYERS,
                    BLUR_SIGMAS, BLUR_KERNEL, MASK_RATIO, TARGET_BAND,
                    DECODER_EMBED_DIM, DECODER_DEPTH, DECODER_HEADS, MLP_RATIO,
                    N_STABILITY_MASKS,
                    JPEG_QUALITY, DEGRADE_BLUR_SIGMA, DEGRADE_BLUR_KERNEL,
                    RESIZE_FACTOR, NOISE_STDS)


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
        blur_0 = self._blur(x, 0)
        blur_1 = self._blur(x, 1)
        blur_2 = self._blur(x, 2)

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
        features = self.model.forward_features(x)
        if self._n_prefix > 0:
            features = features[:, self._n_prefix:]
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


# ==================== 轻量 Decoder ====================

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
        x = self.proj_in(cond_feat)
        mask_float = mask.unsqueeze(-1).float()
        x = x * (1.0 - mask_float) + self.mask_token * mask_float
        x = x + self.pos_embed

        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.proj_out(x)


# ==================== FreqProbe 主模型 ====================

class FreqProbe(nn.Module):
    """
    FreqProbe: 多尺度频率扰动 + 预训练 Backbone 特征空间探测。

    训练: 只训练 LightDecoder，Backbone 冻结。
    评估: 输出原始频率响应向量，由 evaluate.py 做子空间分析。
    """

    def __init__(self):
        super().__init__()
        self.freq_decompose = FreqDecompose()
        self.backbone       = Backbone()
        self.decoder        = LightDecoder()
        self.n_patches      = N_PATCHES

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
        """
        B = band.shape[0]
        P = PATCH_SIZE
        h = w = IMG_SIZE // P
        mask_2d = mask.float().reshape(B, 1, h, w)
        mask_px = F.interpolate(mask_2d, size=(IMG_SIZE, IMG_SIZE),
                                mode="nearest")
        return band * mask_px

    # ---------- 训练 forward ----------

    def forward_train(self, x: torch.Tensor,
                      mask_ratio: float = MASK_RATIO,
                      mask=None,
                      target_band_idx: int = TARGET_BAND):
        """
        训练步：在 masked patch 位置移除指定频段，用 Decoder 预测原始特征。
        返回: (F_pred, F_target, mask)
        """
        B = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[target_band_idx]

        if mask is None:
            mask = self._random_mask(B, self.n_patches, mask_ratio, x.device)

        band_removed = self._band_spatial_mask(target_band, mask)
        x_masked = x - band_removed

        with torch.no_grad():
            F_target = self.backbone(x)
            F_cond   = self.backbone(x_masked)

        F_pred = self.decoder(F_cond, mask)
        return F_pred, F_target, mask

    # ---------- 退化函数 ----------

    def _degrade_jpeg(self, x: torch.Tensor) -> torch.Tensor:
        """
        JPEG 有损压缩退化（batch 级, CPU detour）。
        x: (B, 3, H, W) ImageNet 归一化后的张量
        返回: (B, 3, H, W) 同设备同归一化
        """
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)

        # 反归一化到 [0, 1]
        x_01 = (x * std + mean).clamp(0, 1)

        result = []
        for img_t in x_01:
            pil_img = TF.to_pil_image(img_t.cpu())
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=JPEG_QUALITY)
            buf.seek(0)
            pil_jpg = Image.open(buf).convert("RGB")
            result.append(TF.to_tensor(pil_jpg))

        x_jpeg = torch.stack(result).to(x.device)
        # 重新 ImageNet 归一化
        return (x_jpeg - mean) / std

    def _degrade_blur(self, x: torch.Tensor) -> torch.Tensor:
        """高斯模糊退化"""
        return TF.gaussian_blur(x, kernel_size=DEGRADE_BLUR_KERNEL,
                                sigma=DEGRADE_BLUR_SIGMA)

    def _degrade_resize(self, x: torch.Tensor) -> torch.Tensor:
        """降采样-升采样退化"""
        H, W = x.shape[2], x.shape[3]
        small_H, small_W = int(H * RESIZE_FACTOR), int(W * RESIZE_FACTOR)
        x_small = F.interpolate(x, size=(small_H, small_W), mode="bilinear",
                                align_corners=False)
        return F.interpolate(x_small, size=(H, W), mode="bilinear",
                             align_corners=False)

    def _degrade_noise(self, x: torch.Tensor, std: float) -> torch.Tensor:
        """高斯噪声退化，指定噪声强度"""
        return x + torch.randn_like(x) * std

    # ---------- 特征距离度量 ----------

    @staticmethod
    def _feature_distances(F_orig: torch.Tensor,
                           F_deg: torch.Tensor) -> tuple:
        """
        计算全局特征的 cosine 距离和 L2 距离。
        F_orig, F_deg: (B, N, D) patch 级特征
        返回: (cosine_dist, l2_dist)  各 (B,)
        """
        g_orig = F_orig.mean(dim=1)  # (B, D)
        g_deg  = F_deg.mean(dim=1)   # (B, D)

        cos_sim = F.cosine_similarity(g_orig, g_deg, dim=-1)
        cos_dist = 1.0 - cos_sim     # (B,)

        l2_dist = (g_orig - g_deg).norm(dim=-1)  # (B,)

        return cos_dist, l2_dist

    @staticmethod
    def _patch_distances(F_orig: torch.Tensor,
                         F_deg: torch.Tensor) -> tuple:
        """
        计算 patch 级 cosine 距离和 L2 距离。
        F_orig, F_deg: (B, N, D)
        返回: (cos_dist, l2_dist) 各 (B, N)
        """
        cos_sim = F.cosine_similarity(F_orig, F_deg, dim=-1)  # (B, N)
        cos_dist = 1.0 - cos_sim
        l2_dist = (F_orig - F_deg).norm(dim=-1)  # (B, N)
        return cos_dist, l2_dist

    # ---------- 多域退化轨迹探测 ----------

    @torch.no_grad()
    def compute_degradation_profile(self, x: torch.Tensor,
                                     n_masks: int = N_STABILITY_MASKS) -> dict:
        """
        计算多域退化响应指纹（含多尺度噪声探测）。

        退化信号 (每个退化产生 cosine_dist + l2_dist):
          freq_0/1/2  : 去掉 B_1/B_2/B_3 后的特征偏移 (6D)
          jpeg        : JPEG 压缩后的特征偏移 (2D)
          blur        : 高斯模糊后的特征偏移 (2D)
          resize      : 降采样-升采样后的特征偏移 (2D)
          noise_{std} : 各强度高斯噪声后的特征偏移 (4x2=8D)

        解码器信号:
          dec_cos/l2  : decoder 预测残差 (2D)

        标量信号:
          C           : 多 mask 特征稳定性 (1D)

        总计: 6 + 2 + 2 + 2 + 8 + 2 + 1 = 23 维

        返回: dict, 所有值为 (B,) 张量
        """
        BS = x.shape[0]
        _, B_1, B_2, B_3 = self.freq_decompose(x)
        bands = [B_1, B_2, B_3]
        target_band = bands[TARGET_BAND]

        # ---- 1. 原始特征 ----
        F_orig = self.backbone(x)

        # ---- 2. 频段扰动 (batched) ----
        x_perts = torch.cat([x - b for b in bands], dim=0)
        F_perts = self.backbone(x_perts)
        F_pert_list = F_perts.chunk(3, dim=0)

        freq_0_cos, freq_0_l2 = self._feature_distances(F_orig, F_pert_list[0])
        freq_1_cos, freq_1_l2 = self._feature_distances(F_orig, F_pert_list[1])
        freq_2_cos, freq_2_l2 = self._feature_distances(F_orig, F_pert_list[2])

        # ---- 3. JPEG / blur / resize (batched) ----
        x_jpeg   = self._degrade_jpeg(x)
        x_blur   = self._degrade_blur(x)
        x_resize = self._degrade_resize(x)

        x_deg_3 = torch.cat([x_jpeg, x_blur, x_resize], dim=0)
        F_deg_3 = self.backbone(x_deg_3)
        F_jpeg, F_blur, F_resize = F_deg_3.chunk(3, dim=0)

        jpeg_cos,   jpeg_l2   = self._feature_distances(F_orig, F_jpeg)
        blur_cos,   blur_l2   = self._feature_distances(F_orig, F_blur)
        resize_cos, resize_l2 = self._feature_distances(F_orig, F_resize)

        # ---- 4. 多尺度噪声 (batched) ----
        noise_versions = [self._degrade_noise(x, std) for std in NOISE_STDS]
        x_noise_all = torch.cat(noise_versions, dim=0)
        F_noise_all = self.backbone(x_noise_all)
        F_noise_list = F_noise_all.chunk(len(NOISE_STDS), dim=0)

        noise_results = {}
        for std, F_noise in zip(NOISE_STDS, F_noise_list):
            c, l = self._feature_distances(F_orig, F_noise)
            tag = f"noise_{std}"
            noise_results[f"{tag}_cos"] = c
            noise_results[f"{tag}_l2"]  = l

        # ---- 5. 解码器残差 (全局 + patch 级) + 信号 C ----
        masks_list = [
            self._random_mask(BS, self.n_patches, MASK_RATIO, x.device)
            for _ in range(n_masks)
        ]
        x_masked_all = torch.cat(
            [x - self._band_spatial_mask(target_band, m) for m in masks_list],
            dim=0,
        )
        F_masked_all = self.backbone(x_masked_all)
        F_cond_list  = F_masked_all.chunk(n_masks, dim=0)

        dec_cos_accum = torch.zeros(BS, device=x.device)
        dec_l2_accum  = torch.zeros(BS, device=x.device)
        patch_cos_accum = torch.zeros(BS, self.n_patches, device=x.device)
        patch_l2_accum  = torch.zeros(BS, self.n_patches, device=x.device)
        F_global_list = []

        for F_cond, mask in zip(F_cond_list, masks_list):
            F_pred = self.decoder(F_cond, mask)
            c, l = self._feature_distances(F_orig, F_pred)
            dec_cos_accum += c
            dec_l2_accum  += l
            pc, pl = self._patch_distances(F_orig, F_pred)
            patch_cos_accum += pc
            patch_l2_accum  += pl
            F_global_list.append(F_cond.mean(dim=1))

        dec_cos = dec_cos_accum / n_masks
        dec_l2  = dec_l2_accum  / n_masks

        # patch 级残差统计 (跨 mask 平均后)
        patch_cos = patch_cos_accum / n_masks   # (B, N)
        patch_l2  = patch_l2_accum  / n_masks   # (B, N)

        dec_pcos_mean = patch_cos.mean(dim=1)
        dec_pcos_std  = patch_cos.std(dim=1)
        dec_pcos_max  = patch_cos.max(dim=1).values
        dec_pcos_q90  = torch.quantile(patch_cos, 0.9, dim=1)

        dec_pl2_mean  = patch_l2.mean(dim=1)
        dec_pl2_std   = patch_l2.std(dim=1)
        dec_pl2_max   = patch_l2.max(dim=1).values

        # 空间自相关: patch 残差与 4-邻域均值的 Pearson 相关
        H_p = W_p = IMG_SIZE // PATCH_SIZE   # 16
        grid = patch_cos.view(BS, H_p, W_p)  # (B, 16, 16)
        neighbor_sum = torch.zeros_like(grid)
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            neighbor_sum += torch.roll(grid, shifts=(dy, dx), dims=(1, 2))
        neighbor_mean = neighbor_sum / 4.0
        g_flat = grid.reshape(BS, -1)
        n_flat = neighbor_mean.reshape(BS, -1)
        g_c = g_flat - g_flat.mean(dim=1, keepdim=True)
        n_c = n_flat - n_flat.mean(dim=1, keepdim=True)
        dec_spatial_corr = (g_c * n_c).sum(dim=1) / (
            g_c.norm(dim=1) * n_c.norm(dim=1) + 1e-8
        )  # (B,)

        feat_stack = torch.stack(F_global_list, dim=1)
        sig_c = feat_stack.var(dim=1).mean(dim=-1)

        result = {
            # 频段扰动
            "freq_0_cos": freq_0_cos, "freq_0_l2": freq_0_l2,
            "freq_1_cos": freq_1_cos, "freq_1_l2": freq_1_l2,
            "freq_2_cos": freq_2_cos, "freq_2_l2": freq_2_l2,
            # JPEG / blur / resize
            "jpeg_cos":   jpeg_cos,   "jpeg_l2":   jpeg_l2,
            "blur_cos":   blur_cos,   "blur_l2":   blur_l2,
            "resize_cos": resize_cos, "resize_l2": resize_l2,
            # 全局 decoder 残差
            "dec_cos":    dec_cos,     "dec_l2":    dec_l2,
            # patch 级 decoder 残差统计
            "dec_pcos_mean": dec_pcos_mean, "dec_pcos_std": dec_pcos_std,
            "dec_pcos_max":  dec_pcos_max,  "dec_pcos_q90": dec_pcos_q90,
            "dec_pl2_mean":  dec_pl2_mean,  "dec_pl2_std":  dec_pl2_std,
            "dec_pl2_max":   dec_pl2_max,
            # 空间自相关
            "dec_spatial_corr": dec_spatial_corr,
            # 标量
            "C":          sig_c,
        }
        # 多尺度噪声
        result.update(noise_results)

        return result
