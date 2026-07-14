"""
RDF (Representation Dynamics Fingerprinting) 模型

核心思想:
  将 DINOv2 ViT 的 forward pass 视为特征空间上的离散 Markov 链。
  轨迹似然 P(F_1,...,F_L | real) 在信息论上严格优于终点似然 P(F_L | real)。

两类检测信号:
  Module A - 跨层预测残差: 训练轻量预测器估计转移概率 P(F_j | F_i, real),
             预测残差 = 转移异常
  Module B - 轨道几何统计: 直接从中间层特征计算层间关系,
             无需训练, 作为辅助信号
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from config import (IMG_SIZE, PATCH_SIZE, N_PATCHES, BACKBONE_NAME, BACKBONE_DIM,
                    BACKBONE_WEIGHTS, HOOK_LAYERS,
                    PREDICTOR_EMBED_DIM, PREDICTOR_DEPTH, PREDICTOR_HEADS,
                    PREDICTOR_MLP_RATIO, PREDICTOR_PAIRS)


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


# ==================== Backbone (多层 Hook) ====================

class Backbone(nn.Module):
    """
    冻结的 DINOv2 ViT-B, 通过 hook 提取指定中间层特征。
    返回 dict {layer_idx: (B, N_patches, D)}, 不含 CLS/register token。
    """

    def __init__(self):
        super().__init__()
        if BACKBONE_WEIGHTS is not None:
            self.model = timm.create_model(
                BACKBONE_NAME, pretrained=False, num_classes=0)
            state = torch.load(BACKBONE_WEIGHTS, map_location="cpu")
            self.model.load_state_dict(state, strict=True)
            print(f"Backbone 从本地加载: {BACKBONE_WEIGHTS}")
        else:
            self.model = timm.create_model(
                BACKBONE_NAME, pretrained=True, num_classes=0)
            print(f"Backbone 从 HuggingFace 下载: {BACKBONE_NAME}")

        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()
        self.embed_dim = BACKBONE_DIM

        n_prefix = getattr(self.model, "num_prefix_tokens", 1)
        self._n_prefix = n_prefix

        self._hook_layers = sorted(HOOK_LAYERS)
        self._intermediate = {}
        self._hooks = []
        for idx in self._hook_layers:
            h = self.model.blocks[idx].register_forward_hook(self._make_hook(idx))
            self._hooks.append(h)

    def _make_hook(self, idx: int):
        def hook(module, input, output):
            self._intermediate[idx] = output
        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        """
        提取所有 hook 层特征。
        返回: dict {layer_idx: (B, N_patches, D)}
        """
        self._intermediate = {}
        self.model.forward_features(x)

        result = {}
        for idx in self._hook_layers:
            feat = self._intermediate[idx]
            if self._n_prefix > 0:
                feat = feat[:, self._n_prefix:]
            result[idx] = feat
        return result

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self


# ==================== 跨层预测器 ====================

class CrossLayerPredictor(nn.Module):
    """
    轻量跨层预测器: 从 source 层特征预测 target 层特征。
    架构: Linear proj_in -> pos_embed -> Transformer blocks -> norm -> Linear proj_out
    """

    def __init__(self, input_dim=BACKBONE_DIM, output_dim=BACKBONE_DIM,
                 embed_dim=PREDICTOR_EMBED_DIM, depth=PREDICTOR_DEPTH,
                 heads=PREDICTOR_HEADS, mlp_ratio=PREDICTOR_MLP_RATIO):
        super().__init__()
        self.proj_in   = nn.Linear(input_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, N_PATCHES, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, heads, mlp_ratio) for _ in range(depth)
        ])
        self.norm     = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, output_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, D_in) source 层特征
        返回: (B, N, D_out) 预测的 target 层特征
        """
        x = self.proj_in(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.proj_out(self.norm(x))


# ==================== RDF 主模型 ====================

class RDFModel(nn.Module):
    """
    Representation Dynamics Fingerprinting (RDF)

    训练: 只训练跨层预测器, Backbone 冻结。
    评估: 输出跨层预测残差 (Module A) + 轨道几何统计 (Module B)。
    """

    def __init__(self):
        super().__init__()
        self.backbone    = Backbone()
        self.n_patches   = N_PATCHES
        self.hook_layers = sorted(HOOK_LAYERS)

        self.predictor_pairs = PREDICTOR_PAIRS
        self.predictors = nn.ModuleDict()
        for src, tgt in PREDICTOR_PAIRS:
            key = f"pred_{src}_{tgt}"
            self.predictors[key] = CrossLayerPredictor()

    # ------------------------------------------------------------------ #
    #  训练
    # ------------------------------------------------------------------ #

    def forward_train(self, x: torch.Tensor):
        """
        训练步: backbone 提取多层特征, 各预测器分别预测目标层。
        返回: list of (F_pred, F_target, src_layer, tgt_layer)
        """
        features = self.backbone(x)
        results = []
        for src, tgt in self.predictor_pairs:
            F_src = features[src]
            F_tgt = features[tgt]
            key = f"pred_{src}_{tgt}"
            F_pred = self.predictors[key](F_src)
            results.append((F_pred, F_tgt, src, tgt))
        return results

    # ------------------------------------------------------------------ #
    #  评估: 内部工具
    # ------------------------------------------------------------------ #

    @staticmethod
    def _spatial_autocorr(patch_vals: torch.Tensor, H_p: int, W_p: int) -> torch.Tensor:
        """
        patch 值与 4-邻域均值的 Pearson 相关。
        patch_vals: (B, N)
        返回: (B,)
        """
        BS = patch_vals.shape[0]
        grid = patch_vals.view(BS, H_p, W_p)
        neighbor_sum = torch.zeros_like(grid)
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            neighbor_sum += torch.roll(grid, shifts=(dy, dx), dims=(1, 2))
        neighbor_mean = neighbor_sum / 4.0
        g_flat = grid.reshape(BS, -1)
        n_flat = neighbor_mean.reshape(BS, -1)
        g_c = g_flat - g_flat.mean(dim=1, keepdim=True)
        n_c = n_flat - n_flat.mean(dim=1, keepdim=True)
        corr = (g_c * n_c).sum(dim=1) / (g_c.norm(dim=1) * n_c.norm(dim=1) + 1e-8)
        return corr

    # ------------------------------------------------------------------ #
    #  评估: Module A - 跨层预测残差
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _compute_cross_layer_signals(self, features: dict) -> dict:
        """
        从已提取的特征计算跨层预测残差信号。
        对每个预测器 (src->tgt) 输出 4 个 patch 级统计量。
        """
        result = {}
        H_p = W_p = IMG_SIZE // PATCH_SIZE

        for src, tgt in self.predictor_pairs:
            F_src = features[src]
            F_tgt = features[tgt]
            key = f"pred_{src}_{tgt}"
            F_pred = self.predictors[key](F_src)

            cos_sim  = F.cosine_similarity(F_pred, F_tgt, dim=-1)   # (B, N)
            cos_dist = 1.0 - cos_sim

            prefix = f"cl_{src}_{tgt}"
            result[f"{prefix}_pcos_mean"] = cos_dist.mean(dim=1)
            result[f"{prefix}_pcos_std"]  = cos_dist.std(dim=1)
            result[f"{prefix}_pcos_q90"]  = torch.quantile(cos_dist, 0.9, dim=1)
            result[f"{prefix}_spatial"]   = self._spatial_autocorr(cos_dist, H_p, W_p)

        return result

    # ------------------------------------------------------------------ #
    #  评估: Module B - 轨道几何统计
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _compute_orbit_geometry(self, features: dict) -> dict:
        """
        从已提取的特征计算轨道几何统计, 无需训练。
        """
        result = {}
        layers = self.hook_layers

        for k in range(len(layers) - 1):
            i, j = layers[k], layers[k + 1]
            F_i = features[i]   # (B, N, D)
            F_j = features[j]

            # --- 全局 (mean-pooled) ---
            g_i = F_i.mean(dim=1)   # (B, D)
            g_j = F_j.mean(dim=1)
            delta_g = g_j - g_i

            result[f"og_cos_{i}_{j}"]   = F.cosine_similarity(g_i, g_j, dim=-1)
            result[f"og_align_{i}_{j}"] = F.cosine_similarity(delta_g, g_i, dim=-1)
            result[f"og_mag_{i}_{j}"]   = delta_g.norm(dim=-1) / (g_i.norm(dim=-1) + 1e-8)

            # --- Patch 级 ---
            p_cos   = F.cosine_similarity(F_i, F_j, dim=-1)        # (B, N)
            delta_p = F_j - F_i                                      # (B, N, D)
            p_align = F.cosine_similarity(delta_p, F_i, dim=-1)     # (B, N)

            result[f"op_cos_{i}_{j}_mean"]   = p_cos.mean(dim=1)
            result[f"op_cos_{i}_{j}_std"]    = p_cos.std(dim=1)
            result[f"op_align_{i}_{j}_mean"] = p_align.mean(dim=1)
            result[f"op_align_{i}_{j}_std"]  = p_align.std(dim=1)

        # --- 首尾层跨度 ---
        first, last = layers[0], layers[-1]
        g_first = features[first].mean(dim=1)
        g_last  = features[last].mean(dim=1)
        delta_total = g_last - g_first
        result["orbit_span_cos"] = F.cosine_similarity(g_first, g_last, dim=-1)
        result["orbit_span_mag"] = delta_total.norm(dim=-1) / (g_first.norm(dim=-1) + 1e-8)

        return result

    # ------------------------------------------------------------------ #
    #  评估: 完整信号提取 (一次 backbone forward)
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def compute_all_signals(self, x: torch.Tensor) -> dict:
        """
        提取所有检测信号 (Module A + Module B)。
        只调用一次 backbone forward。
        返回: dict, 值为 (B,) 张量
        """
        features = self.backbone(x)
        result = {}
        result.update(self._compute_cross_layer_signals(features))
        result.update(self._compute_orbit_geometry(features))
        return result

    @torch.no_grad()
    def compute_orbit_only(self, x: torch.Tensor) -> dict:
        """
        仅提取轨道几何信号 (Module B), 不需要训练好的预测器。
        用于 Phase 0 验证。
        """
        features = self.backbone(x)
        return self._compute_orbit_geometry(features)
