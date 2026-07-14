"""
Phase 0 诊断: Patch 级扰动响应 vs 全局扰动响应

核心问题: patch 级空间统计量 (q90, max, std) 是否显著优于全局 mean?
这决定了整个方法的核心假设是否成立。

完全 training-free，无需任何训练或校准。
"""

import os
import sys
import glob
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import timm
from sklearn.metrics import roc_auc_score
from collections import defaultdict, OrderedDict

from config import (
    IMG_SIZE, BACKBONE_NAME, HOOK_LAYERS, EVAL_BATCH, NUM_WORKERS,
    IMAGENET_MEAN, IMAGENET_STD, PERTURBATIONS, SEED,
    GENIMAGE_TINY_DIR, GENIMAGE_GENERATORS,
    CHAMELEON_REAL, CHAMELEON_FAKE, MAX_PER_CLASS, EXP_DIR,
)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ==================== 数据加载 ====================

def collect_image_paths(directory):
    paths = []
    if not os.path.isdir(directory):
        print(f"  [警告] 目录不存在: {directory}")
        return paths
    for ext in ("*.jpg", "*.jpeg", "*.JPEG", "*.png", "*.PNG"):
        paths.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(paths)


class EvalDataset(torch.utils.data.Dataset):
    def __init__(self, paths, max_n=None):
        self.paths = paths[:max_n] if max_n else paths
        self.transform = T.Compose([
            T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(IMG_SIZE),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        return self.transform(img)


# ==================== 扰动函数 ====================

def apply_gaussian_noise(x, sigma):
    """在归一化图像上加高斯噪声"""
    return x + torch.randn_like(x) * sigma


def apply_gaussian_blur(x, kernel_size, sigma):
    """高斯模糊 (逐张应用)"""
    blurred = torch.stack([
        TF.gaussian_blur(img, kernel_size=[kernel_size, kernel_size], sigma=sigma)
        for img in x
    ])
    return blurred


def apply_hf_fft_noise(x, sigma, tau):
    """高频 FFT 噪声 (Efficient Zero-Shot 风格)
    生成频域高通滤波后的噪声，添加到图像
    """
    B, C, H, W = x.shape
    noise = torch.randn_like(x) * sigma
    noise_fft = torch.fft.rfft2(noise)
    # 高频 mask
    freq_h = torch.fft.fftfreq(H, device=x.device)
    freq_w = torch.fft.rfftfreq(W, device=x.device)
    freq_grid = torch.sqrt(freq_h[:, None] ** 2 + freq_w[None, :] ** 2)
    hf_mask = (freq_grid > tau).float()
    noise_fft = noise_fft * hf_mask[None, None, :, :]
    hf_noise = torch.fft.irfft2(noise_fft, s=(H, W))
    return x + hf_noise


def apply_perturbation(x, config):
    """对批量图像应用指定扰动"""
    ptype = config["type"]
    if ptype == "noise":
        return apply_gaussian_noise(x, config["sigma"])
    elif ptype == "blur":
        return apply_gaussian_blur(x, config["kernel"], config["sigma"])
    elif ptype == "hf_fft":
        return apply_hf_fft_noise(x, config["sigma"], config["tau"])
    else:
        raise ValueError(f"未知扰动类型: {ptype}")


# ==================== 模型 & 特征提取 ====================

class PatchFeatureExtractor:
    """提取 DINOv2 中间层的 patch tokens"""

    def __init__(self, model_name, hook_layers, device):
        self.device = device
        self.hook_layers = hook_layers
        self.features = {}

        self.model = timm.create_model(model_name, pretrained=True)
        self.model.eval().to(device)

        # 冻结所有参数
        for p in self.model.parameters():
            p.requires_grad = False

        # 注册 forward hooks
        for layer_idx in hook_layers:
            self.model.blocks[layer_idx].register_forward_hook(
                self._make_hook(layer_idx)
            )
        print(f"  Hook 层: {hook_layers}")

    def _make_hook(self, layer_idx):
        def hook_fn(module, input, output):
            self.features[layer_idx] = output
        return hook_fn

    @torch.no_grad()
    def extract(self, x):
        """提取 patch tokens (去掉 CLS)
        返回: {layer_idx: (B, N_patches, D)}
        """
        self.features.clear()
        _ = self.model(x)
        result = {}
        for layer_idx in self.hook_layers:
            feat = self.features[layer_idx]
            # DINOv2: (B, 1+N, D), 第 0 个是 CLS token
            patch_tokens = feat[:, 1:, :]
            cls_token = feat[:, 0:1, :]
            result[layer_idx] = {
                "patch": patch_tokens,
                "cls": cls_token,
                "global": patch_tokens.mean(dim=1, keepdim=True),
            }
        return result


# ==================== 信号计算 ====================

def compute_cosine_distance(feat_a, feat_b):
    """逐 token 余弦距离, 输入 (B, N, D), 输出 (B, N)"""
    return 1.0 - F.cosine_similarity(feat_a, feat_b, dim=-1)


def extract_map_statistics(dist_map):
    """从 patch 距离 map 中提取空间统计量
    dist_map: (B, N)
    返回: OrderedDict {stat_name: (B,)}
    """
    stats = OrderedDict()
    stats["mean"] = dist_map.mean(dim=1)
    stats["std"]  = dist_map.std(dim=1)
    stats["max"]  = dist_map.max(dim=1).values
    stats["q90"]  = torch.quantile(dist_map.float(), 0.9, dim=1)
    stats["q95"]  = torch.quantile(dist_map.float(), 0.95, dim=1)
    # 偏度
    centered = dist_map - dist_map.mean(dim=1, keepdim=True)
    std_safe = dist_map.std(dim=1, keepdim=True).clamp(min=1e-8)
    stats["skew"] = ((centered / std_safe) ** 3).mean(dim=1)
    # 峰度
    stats["kurt"] = ((centered / std_safe) ** 4).mean(dim=1) - 3.0
    return stats


# ==================== 主评估 ====================

@torch.no_grad()
def evaluate_dataset(extractor, real_paths, fake_paths, max_n=None,
                     dataset_name=""):
    """对一个数据集评估所有扰动 × 所有层 × patch 级 vs 全局"""

    device = extractor.device

    real_ds = EvalDataset(real_paths, max_n=max_n)
    fake_ds = EvalDataset(fake_paths, max_n=max_n)
    print(f"  评估样本: real={len(real_ds)}, fake={len(fake_ds)}")

    real_loader = torch.utils.data.DataLoader(
        real_ds, batch_size=EVAL_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    fake_loader = torch.utils.data.DataLoader(
        fake_ds, batch_size=EVAL_BATCH, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    # 收集分数: key → list of floats
    all_scores = defaultdict(list)
    all_labels = []

    t0 = time.time()
    total_images = 0

    for label, loader, tag in [(0, real_loader, "real"), (1, fake_loader, "fake")]:
        for batch_idx, batch in enumerate(loader):
            batch = batch.to(device)
            B = batch.shape[0]
            all_labels.extend([label] * B)
            total_images += B

            # 提取原始特征 (缓存)
            orig_feats = extractor.extract(batch)

            # 对每种扰动
            for pert_name, pert_cfg in PERTURBATIONS.items():
                # 固定每张图的扰动随机种子 (使不同 run 可比)
                torch.manual_seed(SEED + batch_idx * 1000 + hash(pert_name) % 10000)
                perturbed = apply_perturbation(batch, pert_cfg)
                pert_feats = extractor.extract(perturbed)

                for layer_idx in HOOK_LAYERS:
                    o = orig_feats[layer_idx]
                    p = pert_feats[layer_idx]

                    # ---- Patch 级信号 ----
                    patch_dist = compute_cosine_distance(o["patch"], p["patch"])
                    patch_stats = extract_map_statistics(patch_dist)
                    for stat_name, values in patch_stats.items():
                        key = f"{pert_name}__L{layer_idx}__patch_{stat_name}"
                        all_scores[key].extend(values.cpu().tolist())

                    # ---- 全局信号 (CLS token) ----
                    cls_dist = compute_cosine_distance(o["cls"], p["cls"])
                    key = f"{pert_name}__L{layer_idx}__cls"
                    all_scores[key].extend(cls_dist.squeeze(-1).cpu().tolist())

                    # ---- 全局信号 (global mean pool) ----
                    gmp_dist = compute_cosine_distance(o["global"], p["global"])
                    key = f"{pert_name}__L{layer_idx}__gmp"
                    all_scores[key].extend(gmp_dist.squeeze(-1).cpu().tolist())

            if (batch_idx + 1) % 20 == 0:
                elapsed = time.time() - t0
                speed = total_images / elapsed
                print(f"    [{tag}] batch {batch_idx+1}, "
                      f"已处理 {total_images} 张, {speed:.1f} img/s")

    elapsed = time.time() - t0
    print(f"  总用时: {elapsed:.1f}s, {total_images / elapsed:.1f} img/s")

    # 计算 AUROC
    labels = np.array(all_labels)
    results = OrderedDict()

    for key, scores in all_scores.items():
        scores_arr = np.array(scores)
        # 真实图更敏感 → 距离更大 → score 高 → label=0
        # 假图更不敏感 → 距离更小 → score 低 → label=1
        # AUROC 两个方向都试
        try:
            auc_pos = roc_auc_score(labels, scores_arr)
            auc_neg = roc_auc_score(labels, -scores_arr)
            best_auc = max(auc_pos, auc_neg)
            direction = "+" if auc_pos >= auc_neg else "-"
        except Exception:
            best_auc = 0.5
            direction = "?"
        results[key] = (best_auc, direction)

    return results


def print_results_table(results, dataset_name):
    """按扰动类型分组打印结果"""
    print(f"\n{'=' * 90}")
    print(f" {dataset_name}")
    print(f"{'=' * 90}")

    # 按扰动分组
    pert_names = list(PERTURBATIONS.keys())
    layer_list = HOOK_LAYERS

    # 表头
    header = f"{'扰动':<12} {'层':<5} {'cls':<8} {'gmp':<8} | {'p_mean':<8} {'p_std':<8} {'p_max':<8} {'p_q90':<8} {'p_q95':<8} | {'best'}"
    print(header)
    print("-" * 100)

    best_overall = ("", 0.0)

    for pert in pert_names:
        for layer in layer_list:
            prefix = f"{pert}__L{layer}"
            cls_auc = results.get(f"{prefix}__cls", (0.5, "?"))[0]
            gmp_auc = results.get(f"{prefix}__gmp", (0.5, "?"))[0]
            p_mean  = results.get(f"{prefix}__patch_mean", (0.5, "?"))[0]
            p_std   = results.get(f"{prefix}__patch_std",  (0.5, "?"))[0]
            p_max   = results.get(f"{prefix}__patch_max",  (0.5, "?"))[0]
            p_q90   = results.get(f"{prefix}__patch_q90",  (0.5, "?"))[0]
            p_q95   = results.get(f"{prefix}__patch_q95",  (0.5, "?"))[0]

            # 找这行最大值
            vals = {"cls": cls_auc, "gmp": gmp_auc,
                    "p_mean": p_mean, "p_std": p_std, "p_max": p_max,
                    "p_q90": p_q90, "p_q95": p_q95}
            best_name = max(vals, key=vals.get)
            best_val = vals[best_name]

            if best_val > best_overall[1]:
                best_overall = (f"{prefix}__{best_name}", best_val)

            # 标记最大值
            row = f"{pert:<12} L{layer:<4}"
            row += f" {cls_auc:.4f}  {gmp_auc:.4f}  |"
            row += f" {p_mean:.4f}  {p_std:.4f}  {p_max:.4f}  {p_q90:.4f}  {p_q95:.4f}  |"
            row += f" {best_name}={best_val:.4f}"
            print(row)

    print(f"\n  >>> 最佳信号: {best_overall[0]} = {best_overall[1]:.4f}")
    return best_overall


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()}")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 加载模型
    print(f"\n加载 {BACKBONE_NAME} ...")
    extractor = PatchFeatureExtractor(BACKBONE_NAME, HOOK_LAYERS, device)
    print("模型就绪\n")

    os.makedirs(EXP_DIR, exist_ok=True)
    all_results = {}

    # ========== Chameleon ==========
    print("=" * 90)
    print(" Chameleon 数据集 (跨域零样本)")
    print("=" * 90)

    real_paths = collect_image_paths(CHAMELEON_REAL)
    fake_paths = collect_image_paths(CHAMELEON_FAKE)
    print(f"  Real: {len(real_paths)}, Fake: {len(fake_paths)}")

    results = evaluate_dataset(
        extractor, real_paths, fake_paths,
        max_n=MAX_PER_CLASS, dataset_name="Chameleon"
    )
    best = print_results_table(results, "Chameleon")
    all_results["Chameleon"] = {k: v[0] for k, v in results.items()}

    # ========== GenImage generators ==========
    for gen in GENIMAGE_GENERATORS:
        print(f"\n{'=' * 90}")
        print(f" GenImage: {gen}")
        print("=" * 90)

        real_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "val", "nature")
        fake_dir = os.path.join(GENIMAGE_TINY_DIR, gen, "val", "ai")
        real_paths = collect_image_paths(real_dir)
        fake_paths = collect_image_paths(fake_dir)
        print(f"  Real: {len(real_paths)}, Fake: {len(fake_paths)}")

        if len(real_paths) == 0 or len(fake_paths) == 0:
            print("  [跳过] 数据不足")
            continue

        results = evaluate_dataset(
            extractor, real_paths, fake_paths,
            max_n=500, dataset_name=gen
        )
        best = print_results_table(results, gen)
        all_results[gen] = {k: v[0] for k, v in results.items()}

    # ========== 保存 ==========
    out_path = os.path.join(EXP_DIR, "phase0_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n结果已保存到 {out_path}")

    # ========== 汇总表 ==========
    print("\n" + "=" * 90)
    print(" 汇总: 每个数据集的最佳 patch 级信号 vs 最佳全局信号")
    print("=" * 90)
    print(f"{'数据集':<30} {'最佳全局(cls/gmp)':<20} {'最佳patch级':<20} {'差值':<10}")
    print("-" * 80)

    for ds_name, ds_results in all_results.items():
        best_global = 0.5
        best_patch = 0.5
        for key, auc in ds_results.items():
            if "__cls" in key or "__gmp" in key:
                best_global = max(best_global, auc)
            elif "__patch_" in key:
                best_patch = max(best_patch, auc)
        diff = best_patch - best_global
        marker = "+++" if diff > 0.03 else ("++" if diff > 0.01 else ("+" if diff > 0 else "-"))
        print(f"{ds_name:<30} {best_global:.4f}             {best_patch:.4f}             {diff:+.4f} {marker}")


if __name__ == "__main__":
    main()
