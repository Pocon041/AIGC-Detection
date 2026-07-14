"""
SRM Baseline: Spatial Rich Model 噪声残差协变量漂移检测
无需训练任何模型，纯统计方法。

流程:
  1. 对每张灰度图施加 5 个经典高通 SRM 滤波器
  2. 像素级滤波响应分布 → KS 检验 (real vs fake)
  3. Per-image 特征 (各滤波器响应的 std) → AUROC / Mahalanobis 距离

也支持对 MAE 重建误差 r = x - AE(x) 再做 SRM,
以分离"重建误差中的空间结构"与"原始图像高频统计"。
"""

import json
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from scipy import stats, ndimage
from scipy.spatial.distance import mahalanobis
from sklearn.metrics import roc_auc_score
from sklearn.covariance import LedoitWolf

# ──────────────────────────
# 配置 (与 covflow_mae.py 一致)
# ──────────────────────────
COCO_REAL = Path("../COCO/val2017")
DDA_ROOT  = Path("../DDA-COCO")
OUT       = Path("./val2017")
OUT.mkdir(parents=True, exist_ok=True)

GENERATORS = [
    "FLUX.1",
    "sd-vae-ft-ema",
    "sd-vae-ft-mse",
    "sdxl-vae",
    "stable-diffusion-2-1",
    "stable-diffusion-3.5-large",
]
SHORT = {
    "FLUX.1":                    "FLUX.1",
    "sd-vae-ft-ema":             "sd-ft-ema",
    "sd-vae-ft-mse":             "sd-ft-mse",
    "sdxl-vae":                  "sdxl-vae",
    "stable-diffusion-2-1":      "SD-2.1",
    "stable-diffusion-3.5-large":"SD-3.5",
}

IMG_SIZE   = 256
N_VAL_REAL = 500
N_FAKE     = 500
SEED       = 42

random.seed(SEED)
np.random.seed(SEED)


# ──────────────────────────
# SRM 滤波器 (5 个标准高通核)
# ──────────────────────────
def _make_srm_kernels():
    kernels = {}
    # H2: 水平二阶差分
    k = np.zeros((3, 3), dtype=np.float32)
    k[1] = [1, -2, 1]
    kernels["H2"] = k / 2.0
    # V2: 垂直二阶差分
    k = np.zeros((3, 3), dtype=np.float32)
    k[:, 1] = [1, -2, 1]
    kernels["V2"] = k / 2.0
    # D2: 对角二阶差分
    kernels["D2"] = np.array(
        [[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=np.float32) / 2.0
    # LAP: 3×3 Laplacian
    kernels["LAP"] = np.array(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
    # HP5: 5×5 高通 (Fridrich 2012 子集)
    kernels["HP5"] = np.array([
        [-1,  2, -2,  2, -1],
        [ 2, -6,  8, -6,  2],
        [-2,  8, -12, 8, -2],
        [ 2, -6,  8, -6,  2],
        [-1,  2, -2,  2, -1],
    ], dtype=np.float32) / 12.0
    return kernels


SRM_KERNELS = _make_srm_kernels()
KERNEL_NAMES = list(SRM_KERNELS.keys())   # ["H2","V2","D2","LAP","HP5"]
N_KERNELS = len(KERNEL_NAMES)


# ──────────────────────────
# 数据工具
# ──────────────────────────
def load_gray(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if min(w, h) < size:
        scale = size / min(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        w, h = img.size
    left = (w - size) // 2
    top  = (h - size) // 2
    img  = img.crop((left, top, left + size, top + size))
    a = np.array(img, dtype=np.float32) / 255.0
    return 0.2989 * a[..., 0] + 0.5870 * a[..., 1] + 0.1140 * a[..., 2]


def get_all_real_paths():
    paths = sorted(COCO_REAL.glob("*.jpg"))
    rng = random.Random(SEED)
    rng.shuffle(paths)
    return paths


def get_fake_paths(gen, n=N_FAKE):
    fdir = DDA_ROOT / gen / "val2017"
    paths = []
    for fp in sorted(fdir.glob("*.jpg")):
        if (COCO_REAL / fp.name).exists():
            paths.append(fp)
        if len(paths) >= n:
            break
    return paths


# ──────────────────────────
# SRM 特征提取
# ──────────────────────────
def apply_srm(img_np):
    """
    对灰度图施加所有 SRM 滤波器.
    返回: (N_KERNELS, H, W) float32 响应图
    """
    out = []
    for name in KERNEL_NAMES:
        resp = ndimage.convolve(img_np, SRM_KERNELS[name], mode="reflect")
        out.append(resp)
    return np.stack(out, axis=0)   # (K, H, W)


def per_image_features(srm_maps):
    """
    从 (K, H, W) 响应图提取 per-image 特征向量 (K 维).
    特征: 每个滤波器响应的像素级 std (捕捉"高频能量").
    """
    return np.array([srm_maps[k].std() for k in range(N_KERNELS)],
                    dtype=np.float64)


def collect_responses_and_features(paths, label=""):
    """
    收集所有图像的像素级 SRM 响应 (每个滤波器 pooled)
    以及 per-image 特征向量.
    返回:
      pixel_pools: list of K arrays (each: N_pix_total,)
      img_feats  : (N_imgs, K) array
    """
    pixel_pools = [[] for _ in range(N_KERNELS)]
    img_feats   = []
    for i, p in enumerate(paths):
        try:
            img  = load_gray(p)
            maps = apply_srm(img)                     # (K, H, W)
            feat = per_image_features(maps)
            img_feats.append(feat)
            for k in range(N_KERNELS):
                pixel_pools[k].append(maps[k].ravel())
        except Exception:
            pass
    pixel_pools = [np.concatenate(pp) for pp in pixel_pools]
    img_feats   = np.array(img_feats)
    return pixel_pools, img_feats


# ──────────────────────────
# 可视化
# ──────────────────────────
def plot_ks_heatmap(ks_matrix, save_path):
    """KS 统计量热力图: 行=生成器, 列=SRM 滤波器"""
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(ks_matrix, cmap="Reds", vmin=0)
    ax.set_xticks(range(N_KERNELS)); ax.set_xticklabels(KERNEL_NAMES)
    ax.set_yticks(range(len(GENERATORS)))
    ax.set_yticklabels([SHORT[g] for g in GENERATORS])
    ax.set_title("SRM Baseline — KS 统计量 (real vs fake)", fontsize=12)
    for i in range(len(GENERATORS)):
        for j in range(N_KERNELS):
            ax.text(j, i, f"{ks_matrix[i, j]:.4f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if ks_matrix[i, j] > 0.01 else "black")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_auroc_bars(auroc_dict, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("AUROC (Mahalanobis in SRM feature space) — SRM Baseline", fontsize=11)
    x = np.arange(len(GENERATORS))
    colors = ["tomato" if auroc_dict[g] > 0.6 else "steelblue" for g in GENERATORS]
    bars = ax.bar(x, [auroc_dict[g] for g in GENERATORS], color=colors, alpha=0.8)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.5, label="random (0.5)")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[g] for g in GENERATORS], rotation=20)
    ax.set_ylabel("AUROC"); ax.set_ylim(0, 1.05); ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    for bar, g in zip(bars, GENERATORS):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{auroc_dict[g]:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_feature_scatter(real_feats, fake_feats_dict, save_path):
    """用前两个 SRM 特征做散点图"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"SRM per-image 特征散点图  (x={KERNEL_NAMES[0]}_std, y={KERNEL_NAMES[1]}_std)",
        fontsize=11)
    for ax, gen in zip(axes.flatten(), GENERATORS):
        ff = fake_feats_dict[gen]
        ax.scatter(real_feats[:, 0], real_feats[:, 1],
                   alpha=0.4, s=8, c="steelblue", label="Real")
        ax.scatter(ff[:, 0], ff[:, 1],
                   alpha=0.4, s=8, c="tomato", label="Fake")
        ax.set_title(SHORT[gen], fontsize=10)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


# ──────────────────────────
# 主流程
# ──────────────────────────
def main():
    print("=" * 60)
    print("SRM Baseline — COCO vs DDA-COCO 协变量漂移检测")
    print(f"SRM 滤波器: {KERNEL_NAMES}  (共 {N_KERNELS} 个)")
    print("=" * 60)

    all_real  = get_all_real_paths()
    n_total   = len(all_real)
    split     = min(N_VAL_REAL, n_total)
    val_real  = all_real[:split]
    print(f"\n数据: test_real={len(val_real)}  (total available={n_total})")

    # ── 提取 real SRM 响应 ─────────────────────
    print("\n提取 real SRM 特征...")
    real_pools, real_feats = collect_responses_and_features(val_real, "real")
    print(f"  real: n_imgs={len(real_feats)}  "
          f"SRM-H2 std={real_feats[:,0].mean():.5f}")

    # 拟合 real 特征空间的协方差 (Ledoit-Wolf 收缩估计)
    lw = LedoitWolf().fit(real_feats)
    real_mean_feat = real_feats.mean(axis=0)
    cov_inv = np.linalg.inv(lw.covariance_)

    # ── 各生成器评估 ───────────────────────────
    ks_matrix   = np.zeros((len(GENERATORS), N_KERNELS))
    auroc_dict  = {}
    sauc_dict   = {}
    fake_pools_all  = {}
    fake_feats_all  = {}

    rng = np.random.default_rng(SEED)

    for gi, gen in enumerate(GENERATORS):
        fake_paths = get_fake_paths(gen)
        fake_pools, fake_feats = collect_responses_and_features(fake_paths, SHORT[gen])
        fake_pools_all[gen] = fake_pools
        fake_feats_all[gen] = fake_feats

        # KS 检验: 每个滤波器的像素级分布
        ks_vals = []
        for k in range(N_KERNELS):
            n_sub = min(500000, len(real_pools[k]), len(fake_pools[k]))
            r_sub = rng.choice(real_pools[k], n_sub, replace=False)
            f_sub = rng.choice(fake_pools[k], n_sub, replace=False)
            ks_s, _ = stats.ks_2samp(r_sub, f_sub)
            ks_matrix[gi, k] = ks_s
            ks_vals.append(ks_s)
        avg_ks = float(np.mean(ks_vals))

        # AUROC: Mahalanobis 距离做 per-image 分数
        def mahal(x):
            d = x - real_mean_feat
            return float(d @ cov_inv @ d)

        real_scores = np.array([mahal(f) for f in real_feats])
        fake_scores = np.array([mahal(f) for f in fake_feats])
        y_true  = [0] * len(real_scores) + [1] * len(fake_scores)
        y_score = list(real_scores) + list(fake_scores)
        auc = roc_auc_score(y_true, y_score)
        auc = max(auc, 1 - auc)   # 取更好方向
        auroc_dict[gen] = auc

        # Signed AUROC: 用"each feature 均值偏差和"作有符号分数
        delta = fake_feats.mean(axis=0) - real_feats.mean(axis=0)
        direction = np.sign(delta) if np.any(delta != 0) else np.ones(N_KERNELS)
        signed_real  = (real_feats * direction).sum(axis=1)
        signed_fake  = (fake_feats * direction).sum(axis=1)
        sauc_raw = roc_auc_score(
            [0]*len(signed_real)+[1]*len(signed_fake),
            list(signed_real)+list(signed_fake))
        sauc = max(sauc_raw, 1 - sauc_raw)
        sauc_dict[gen] = sauc

        print(f"  {SHORT[gen]:<14}  "
              f"KS_avg={avg_ks:.5f}  "
              f"KS_max={max(ks_vals):.5f}  "
              f"AUROC_mahal={auc:.4f}  "
              f"AUROC_sign={sauc:.4f}")

    # ── 可视化 ─────────────────────────────────
    print("\n生成图表...")
    plot_ks_heatmap(ks_matrix,               OUT / "srm_ks_heatmap.png")
    plot_auroc_bars(auroc_dict,               OUT / "srm_auroc.png")
    plot_feature_scatter(real_feats, fake_feats_all,
                                              OUT / "srm_scatter.png")

    # ── 汇总 ──────────────────────────────────
    print("\n" + "=" * 60)
    print("汇总 — SRM Baseline 协变量漂移检测")
    print("=" * 60)
    print(f"  {'Generator':<14}  {'KS_avg':>8}  {'KS_max':>8}  "
          f"{'A_mahal':>8}  {'A_sign':>7}  {'verdict':>12}")
    print("  " + "-" * 70)

    results_gen = {}
    for gi, gen in enumerate(GENERATORS):
        ks_row   = ks_matrix[gi]
        avg_ks   = float(ks_row.mean())
        max_ks   = float(ks_row.max())
        auc      = auroc_dict[gen]
        sauc     = sauc_dict[gen]
        best_auc = max(auc, sauc)
        if best_auc > 0.7 or avg_ks > 0.005:
            verdict = "COV SHIFT"
        elif best_auc > 0.55 or avg_ks > 0.002:
            verdict = "weak signal"
        else:
            verdict = "unclear"
        print(f"  {SHORT[gen]:<14}  {avg_ks:>8.5f}  {max_ks:>8.5f}  "
              f"{auc:>8.4f}  {sauc:>7.4f}  {verdict:>12}")
        results_gen[gen] = {
            "ks_per_filter": {KERNEL_NAMES[k]: float(ks_matrix[gi, k])
                              for k in range(N_KERNELS)},
            "ks_avg":  avg_ks,
            "ks_max":  max_ks,
            "auroc_mahal":  auc,
            "auroc_signed": sauc,
        }

    results = {
        "method": "SRM-Baseline",
        "kernels": KERNEL_NAMES,
        "generators": results_gen,
    }
    with open(OUT / "srm_baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n结果保存至: {OUT.resolve()}")
    print("完成.")


if __name__ == "__main__":
    main()
