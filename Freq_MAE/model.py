import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (IMG_SIZE, PATCH_SIZE, BLUR_SIGMA, BLUR_KERNEL,
                    ENCODER_EMBED_DIM, ENCODER_DEPTH, ENCODER_HEADS,
                    DECODER_EMBED_DIM, DECODER_DEPTH, DECODER_HEADS,
                    MLP_RATIO)


# ==================== 频率分离 ====================

_blur_kernel_cache: dict = {}


def _build_gaussian_kernel(sigma: float, kernel_size: int,
                            device: torch.device) -> torch.Tensor:
    """
    构建深度可分离高斯核，形状 (3, 1, K, K)。
    """
    x = torch.arange(kernel_size, dtype=torch.float32, device=device) \
        - kernel_size // 2
    gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel_2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)          # (K, K)
    kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)              # (1, 1, K, K)
    return kernel_2d.expand(3, 1, kernel_size, kernel_size).contiguous()


def freq_decompose(x: torch.Tensor,
                   sigma: float = BLUR_SIGMA,
                   kernel_size: int = BLUR_KERNEL):
    """
    将图像 x: (B, 3, H, W) 分解为低频 L 和高频 H。
      L = Gaussian-blur(x)     —— 全局结构、语义
      H = x - L                —— 纹理、噪声、细节
    """
    device = x.device
    key = (sigma, kernel_size, str(device))
    if key not in _blur_kernel_cache:
        _blur_kernel_cache[key] = _build_gaussian_kernel(
            sigma, kernel_size, device)
    kernel = _blur_kernel_cache[key]
    pad = kernel_size // 2
    L = F.conv2d(x, kernel, padding=pad, groups=3)
    H = x - L
    return L, H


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


# ==================== FreqMAE ====================

class FreqMAE(nn.Module):
    """
    频率域 MAE（无空间随机 masking）：
      - Encoder 接收全部 N 个 patch 的低频内容 L_patches
      - Decoder 输出高频内容 H_patches 的概率分布参数 (μ, log_σ)
      - 检测信号 = 高频实际值 H_gt 在预测分布下的 NLL
                  NLL 高 → 模型对高频内容"意外" → 可能是 AI 图

    训练: forward(x) → (mu, log_sigma, h_gt)，形状均 (B, N, P*P*3)
    评估: forward(x) 同上，然后调用 losses.image_nll_scores() 得到逐图分数
    """

    def __init__(self):
        super().__init__()
        self.patch_size = PATCH_SIZE
        self.n_patches  = (IMG_SIZE // PATCH_SIZE) ** 2   # 256
        patch_dim       = PATCH_SIZE * PATCH_SIZE * 3     # 768

        # Patch 线性嵌入（处理低频 patch）
        self.patch_embed = nn.Linear(patch_dim, ENCODER_EMBED_DIM)

        # 可学习位置编码
        self.enc_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, ENCODER_EMBED_DIM))
        self.dec_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, DECODER_EMBED_DIM))

        # Encoder：标准 ViT blocks
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(ENCODER_EMBED_DIM, ENCODER_HEADS, MLP_RATIO)
            for _ in range(ENCODER_DEPTH)
        ])
        self.enc_norm = nn.LayerNorm(ENCODER_EMBED_DIM)

        # Decoder：轻量 Transformer
        self.dec_proj = nn.Linear(ENCODER_EMBED_DIM, DECODER_EMBED_DIM)
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(DECODER_EMBED_DIM, DECODER_HEADS, MLP_RATIO)
            for _ in range(DECODER_DEPTH)
        ])
        self.dec_norm = nn.LayerNorm(DECODER_EMBED_DIM)

        # 输出头：预测 (μ, log_σ)，输出维度 = 2 * patch_dim
        self.head = nn.Linear(DECODER_EMBED_DIM, patch_dim * 2)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) → (B, N, P*P*3)"""
        B, C, H, W = img.shape
        P = self.patch_size
        h = w = H // P
        x = img.reshape(B, C, h, P, w, P)
        x = x.permute(0, 2, 4, 1, 3, 5)      # (B, h, w, C, P, P)
        return x.reshape(B, h * w, C * P * P)

    def forward(self, x: torch.Tensor):
        """
        x: (B, 3, H, W)，归一化到 [-1, 1]

        返回:
          mu        (B, N, P*P*3) — 预测的高频均值
          log_sigma (B, N, P*P*3) — 预测的高频对数标准差
          h_gt      (B, N, P*P*3) — 实际高频内容（训练目标）
        """
        L, H = freq_decompose(x)
        L_patches = self.patchify(L)          # (B, N, D_patch)
        H_patches = self.patchify(H)          # (B, N, D_patch) — ground truth

        # Encode 低频 patch
        tokens = self.patch_embed(L_patches) + self.enc_pos_embed
        for blk in self.encoder_blocks:
            tokens = blk(tokens)
        tokens = self.enc_norm(tokens)        # (B, N, D_enc)

        # Decode → 预测高频分布参数
        dec = self.dec_proj(tokens) + self.dec_pos_embed
        for blk in self.decoder_blocks:
            dec = blk(dec)
        dec = self.dec_norm(dec)              # (B, N, D_dec)

        out = self.head(dec)                  # (B, N, 2*D_patch)
        mu, log_sigma = out.chunk(2, dim=-1)  # 各 (B, N, D_patch)

        # 限制 log_sigma 范围，防止数值爆炸
        log_sigma = log_sigma.clamp(-8.0, 8.0)

        return mu, log_sigma, H_patches
