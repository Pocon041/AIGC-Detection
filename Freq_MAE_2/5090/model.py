import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from config import (IMG_SIZE, PATCH_SIZE, BLUR_SIGMA, BLUR_KERNEL,
                    ENCODER_EMBED_DIM, ENCODER_DEPTH, ENCODER_HEADS,
                    DECODER_EMBED_DIM, DECODER_DEPTH, DECODER_HEADS,
                    MLP_RATIO, MASK_RATIO)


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

def _build_gaussian_kernel(sigma: float, kernel_size: int) -> torch.Tensor:
    x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-x.pow(2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    k2d = (gauss.unsqueeze(0) * gauss.unsqueeze(1))
    k2d = k2d.unsqueeze(0).unsqueeze(0)
    return k2d.expand(3, 1, kernel_size, kernel_size).contiguous()


class FreqMAE(nn.Module):
    """
    频率域 + 空间 MAE（方案三 + 跨 mask 一致性扩展）：

      训练：Encoder 看完整 L；随机 mask 75% H patches；
            Decoder 结合 encoder 输出 + 可见 H patches + mask token 预测 masked H。
            Loss 仅在 masked 位置计算。

      评估（NLL）：K 次随机 mask，NLL 取均值。

      评估（一致性）：互补 mask 对 + H_override 注入，测量跨 mask 预测一致性。
                      H_override 允许将模型自身的预测输出作为"虚拟上下文"注入 decoder，
                      而非使用真实 H patches，用于计算上下文替换前后 NLL 的变化量 Δ。

    forward(x, mask_ratio, mask, H_override) -> (mu, log_sigma, h_gt, mask)
      H_override: 若非 None，用其替换 decoder 可见位置的真实 H patches。
                  形状 (B, N, patch_dim)，与 mu 输出同空间。
    """

    def __init__(self):
        super().__init__()
        self.patch_size = PATCH_SIZE
        self.n_patches  = (IMG_SIZE // PATCH_SIZE) ** 2
        patch_dim       = PATCH_SIZE * PATCH_SIZE * 3

        self.register_buffer(
            '_blur_kernel',
            _build_gaussian_kernel(BLUR_SIGMA, BLUR_KERNEL)
        )
        self._blur_pad = BLUR_KERNEL // 2

        self.patch_embed  = nn.Linear(patch_dim, ENCODER_EMBED_DIM)
        self.H_patch_proj = nn.Linear(patch_dim, DECODER_EMBED_DIM)
        self.mask_token   = nn.Parameter(torch.zeros(1, 1, DECODER_EMBED_DIM))

        self.enc_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, ENCODER_EMBED_DIM))
        self.dec_pos_embed = nn.Parameter(
            torch.zeros(1, self.n_patches, DECODER_EMBED_DIM))

        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(ENCODER_EMBED_DIM, ENCODER_HEADS, MLP_RATIO)
            for _ in range(ENCODER_DEPTH)
        ])
        self.enc_norm = nn.LayerNorm(ENCODER_EMBED_DIM)

        self.dec_proj = nn.Linear(ENCODER_EMBED_DIM, DECODER_EMBED_DIM)
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(DECODER_EMBED_DIM, DECODER_HEADS, MLP_RATIO)
            for _ in range(DECODER_DEPTH)
        ])
        self.dec_norm = nn.LayerNorm(DECODER_EMBED_DIM)

        self.head = nn.Linear(DECODER_EMBED_DIM, patch_dim * 2)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.enc_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.dec_pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token,    std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, N, P*P*3)"""
        B, C, H, W = img.shape
        P = self.patch_size
        h = w = H // P
        x = img.reshape(B, C, h, P, w, P)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, h * w, C * P * P)

    def _freq_decompose(self, x: torch.Tensor):
        L = F.conv2d(x, self._blur_kernel, padding=self._blur_pad, groups=3)
        return L, x - L

    def _random_mask(self, B: int, N: int, mask_ratio: float,
                     device: torch.device) -> torch.Tensor:
        """返回 (B, N) bool tensor，True = 被 mask（需要预测）"""
        n_masked = int(N * mask_ratio)
        noise = torch.rand(B, N, device=device)
        ids   = torch.argsort(noise, dim=1)
        mask  = torch.zeros(B, N, dtype=torch.bool, device=device)
        mask.scatter_(1, ids[:, :n_masked], True)
        return mask

    def forward(self, x: torch.Tensor,
                mask_ratio: float = MASK_RATIO,
                mask: Optional[torch.Tensor] = None,
                H_override: Optional[torch.Tensor] = None):
        """
        x          : (B, 3, H, W)，归一化到 [-1, 1]
        mask_ratio : 被 mask 的 H patch 比例
        mask       : 外部指定的 (B, N) bool；为 None 时随机生成
        H_override : (B, N, patch_dim)；若非 None，以其替换 decoder 可见位置的
                     真实 H patches。用于一致性评估：将模型对互补半区的预测值
                     注入为"虚拟上下文"，观察预测结果变化量 Δ。
                     注意：masked 位置仍使用 mask_token，不受 H_override 影响。

        返回: (mu, log_sigma, h_gt, mask)
          mu, log_sigma, h_gt : (B, N, patch_dim)
          mask                : (B, N) bool
        """
        B = x.shape[0]
        L, H = self._freq_decompose(x)
        L_patches = self.patchify(L)
        H_patches = self.patchify(H)

        # ---- Encoder：全部低频 patches ----
        tokens = self.patch_embed(L_patches) + self.enc_pos_embed
        for blk in self.encoder_blocks:
            tokens = blk(tokens)
        tokens = self.enc_norm(tokens)

        # ---- 生成随机 mask ----
        if mask is None:
            mask = self._random_mask(B, self.n_patches, mask_ratio, x.device)

        # ---- Decoder 输入 ----
        dec = self.dec_proj(tokens) + self.dec_pos_embed

        # 高频上下文注入：
        #   可见位置 → H_patch_proj(H_context_i)  （真实 H 或外部注入的虚拟 H）
        #   被 mask 位置 → mask_token
        H_context = H_override if H_override is not None else H_patches
        H_proj    = self.H_patch_proj(H_context)          # (B, N, D_dec)
        mask_exp  = mask.unsqueeze(-1)                     # (B, N, 1)
        H_input   = torch.where(mask_exp,
                                self.mask_token.expand(B, self.n_patches, -1),
                                H_proj)
        dec = dec + H_input

        for blk in self.decoder_blocks:
            dec = blk(dec)
        dec = self.dec_norm(dec)

        out = self.head(dec)
        mu, log_sigma = out.chunk(2, dim=-1)
        log_sigma = log_sigma.clamp(-8.0, 8.0)

        return mu, log_sigma, H_patches, mask
