"""
简化版 CovariateFlow 实现
参考: "Can Your Generative Model Detect OOD Covariate Shift?" (ECCV 2024 Workshop)
     https://arxiv.org/abs/2409.03043

核心思路 (与原文一致):
  x_L = gaussian_filter(x, sigma)      低频分量
  x_H = x - x_L                        高频残差

  训练: 在 COCO real 图上学习条件分布 P(x_H | x_L)
        模型输出: mu(x_L), sigma(x_L) — 异方差高斯
        损失: 负对数似然  -log p(x_H | x_L)

  测试: 对 real 和每个生成器的 fake 图计算 per-image log-likelihood
        若 fake 的 score 显著低于 real → 检测到协变量漂移
        量化: AUROC (real=正类, fake=负类)

  原文使用 conditional NF (16层 coupling); 这里用条件高斯模型 (SDL等价)
  足够做初步判断.
"""

import math
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score, roc_curve

# ──────────────────────────
# 配置
# ──────────────────────────
COCO_REAL = Path(r"D:\COCO\val2017")
DDA_ROOT  = Path(r"D:\DDA-COCO\DDA-COCO")
OUT       = Path(r"D:\OOD\Conv_Shift_Test")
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
    "FLUX.1": "FLUX.1",
    "sd-vae-ft-ema": "sd-ft-ema",
    "sd-vae-ft-mse": "sd-ft-mse",
    "sdxl-vae": "sdxl-vae",
    "stable-diffusion-2-1": "SD-2.1",
    "stable-diffusion-3.5-large": "SD-3.5",
}

IMG_SIZE   = 256
SIGMA      = 8          # 等价于论文的 sigma=1 on 32x32
N_TRAIN    = 400        # 用于训练的 real 图像数
N_VAL_REAL = 100        # 用于测试的 real 图像数 (不与训练重叠)
N_FAKE     = 500        # 每个生成器的 fake 图像数
BATCH_SIZE = 16
EPOCHS     = 40
LR         = 1e-3
HIDDEN_CH  = 64
SEED       = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ──────────────────────────
# 数据工具
# ──────────────────────────
def load_gray(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.array(img, dtype=np.float32) / 255.0
    return 0.2989 * a[..., 0] + 0.5870 * a[..., 1] + 0.1140 * a[..., 2]


def decompose(img_np, sigma=SIGMA):
    """返回 (x_L, x_H) 均为 float32 numpy 数组"""
    low = gaussian_filter(img_np.astype(np.float64), sigma).astype(np.float32)
    return low, (img_np - low).astype(np.float32)


def get_real_paths(n):
    """按文件名排序后取前 n 张"""
    return sorted(COCO_REAL.glob("*.jpg"))[:n]


def get_fake_paths(gen, n):
    fdir = DDA_ROOT / gen / "val2017"
    # 只取在 real 里也有对应文件的 (同文件名)
    paths = []
    for fp in sorted(fdir.glob("*.jpg")):
        if (COCO_REAL / fp.name).exists():
            paths.append(fp)
        if len(paths) >= n:
            break
    return paths


class ImageDataset(torch.utils.data.Dataset):
    """加载图像列表, 返回 (x_L, x_H) tensor pair"""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_gray(self.paths[idx])
        lp, hp = decompose(img)
        # (1, H, W) tensors
        return (torch.from_numpy(lp).unsqueeze(0),
                torch.from_numpy(hp).unsqueeze(0))


# ──────────────────────────
# 模型: 条件高斯 P(x_H | x_L)
# ──────────────────────────
class ConditionalGaussian(nn.Module):
    """
    给定 x_L, 预测 x_H 的逐像素高斯分布:
      x_H | x_L ~ N(mu(x_L), exp(log_sigma(x_L))^2)
    
    这等价于论文中的 SDL (Signal-Dependent Layer),
    捕捉高频分量对低频信号的异方差依赖关系.

    架构: 3层 CNN with residual connections
    输入: x_L  (B, 1, H, W)
    输出: mu, log_sigma  各 (B, 1, H, W)
    """
    def __init__(self, hidden=HIDDEN_CH):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.out   = nn.Conv2d(hidden, 2, 1)
        self.act   = nn.ELU()

    def forward(self, x_L):
        h = self.act(self.conv1(x_L))
        h = self.act(self.conv2(h)) + h
        h = self.act(self.conv3(h)) + h
        out = self.out(h)
        mu        = out[:, :1]                        # (B,1,H,W)
        log_sigma = out[:, 1:].clamp(-6.0, 3.0)      # 限制范围防止爆炸
        return mu, log_sigma

    def log_prob(self, x_H, x_L):
        """
        计算 log p(x_H | x_L) 的像素平均值, 返回 (B,) tensor.
        log p = -0.5*(x_H - mu)^2/sigma^2 - log_sigma - 0.5*log(2pi)
        """
        mu, log_sigma = self(x_L)
        sigma = torch.exp(log_sigma)
        nll_pixel = (0.5 * ((x_H - mu) / sigma) ** 2
                     + log_sigma
                     + 0.5 * math.log(2 * math.pi))
        return -nll_pixel.mean(dim=[1, 2, 3])   # (B,)  越大越像 real


# ──────────────────────────
# 训练
# ──────────────────────────
def train(model, train_paths):
    dataset = ImageDataset(train_paths)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    model.train()
    print(f"\n训练条件高斯模型 ({len(train_paths)} 张图, {EPOCHS} epochs)...")

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for x_L, x_H in loader:
            x_L, x_H = x_L.to(device), x_H.to(device)
            loss = -model.log_prob(x_H, x_L).mean()   # 最小化 NLL
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(x_L)
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            avg = total_loss / len(dataset)
            print(f"  epoch {epoch:3d}/{EPOCHS}  NLL={avg:.4f}")

    torch.save(model.state_dict(), OUT / "covflow_model.pt")
    print(f"  模型保存至 covflow_model.pt")


# ──────────────────────────
# 评估: 计算 per-image log-likelihood
# ──────────────────────────
@torch.no_grad()
def score_images(model, paths):
    """返回每张图的 log p(x_H | x_L) (标量列表)"""
    model.eval()
    scores = []
    for p in paths:
        try:
            img = load_gray(p)
            lp, hp = decompose(img)
            x_L = torch.from_numpy(lp).unsqueeze(0).unsqueeze(0).to(device)
            x_H = torch.from_numpy(hp).unsqueeze(0).unsqueeze(0).to(device)
            s = model.log_prob(x_H, x_L).item()
            scores.append(s)
        except Exception:
            pass
    return scores


@torch.no_grad()
def collect_zscores(model, paths, n_pixels=2000):
    """
    z = (x_H - mu(x_L)) / sigma(x_L)  逐像素标准化残差.
    对每张图随机采样 n_pixels 个像素, 汇总成一个大数组.

    若模型完全捕捉了 P(x_H | x_L):
      real 图的 z ~ N(0,1)
    若存在协变量漂移:
      fake 图的 z 分布偏离 N(0,1) (方差偏小 = 图像太平滑)
    """
    model.eval()
    zs = []
    for p in paths:
        try:
            img = load_gray(p)
            lp, hp = decompose(img)
            x_L = torch.from_numpy(lp).unsqueeze(0).unsqueeze(0).to(device)
            x_H = torch.from_numpy(hp).unsqueeze(0).unsqueeze(0).to(device)
            mu, log_sigma = model(x_L)
            sigma = torch.exp(log_sigma)
            z = ((x_H - mu) / sigma).cpu().numpy().ravel()
            idx = np.random.choice(len(z), min(n_pixels, len(z)), replace=False)
            zs.append(z[idx])
        except Exception:
            pass
    return np.concatenate(zs)


def compute_nsd(scores, ref_mean, ref_std):
    """
    NSD (Normalized Score Distance):
      NSD(x) = |log p(x) - mean_real| / std_real

    in-distribution (real) 图像: NSD ≈ 0
    OOD (fake) 图像: NSD 明显偏离 0 (可能偏高或偏低)
    用 NSD 做 AUROC: fake=正类(异常), real=负类(正常)
    """
    arr = np.array(scores, dtype=np.float64)
    return np.abs(arr - ref_mean) / (ref_std + 1e-8)


# ──────────────────────────
# 可视化
# ──────────────────────────
def plot_nsd_distributions(real_nsd, fake_nsd_dict, save_path):
    """NSD 分布对比: real vs 各生成器 (real 应集中在 0 附近, fake 偏离)"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"NSD = |log p(x_H|x_L) - mean_real| / std_real\n"
        f"Covariate shift: fake NSD should be higher than real NSD",
        fontsize=12)

    real_arr = np.array(real_nsd)
    all_vals = list(real_nsd)
    for v in fake_nsd_dict.values():
        all_vals.extend(v)
    hi = np.percentile(all_vals, 98)
    bins = np.linspace(0, hi, 60)

    for ax, gen in zip(axes.flatten(), GENERATORS):
        fake_arr = np.array(fake_nsd_dict[gen])
        ax.hist(real_arr, bins=bins, density=True, alpha=0.6,
                color="steelblue", label=f"Real  mean={real_arr.mean():.3f}")
        ax.hist(fake_arr, bins=bins, density=True, alpha=0.6,
                color="tomato",  label=f"Fake  mean={fake_arr.mean():.3f}")
        ax.set_title(SHORT[gen], fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_zscore_distributions(real_z, fake_z_dict, ks_dict, save_path):
    """z-score 分布对比: real 应近似 N(0,1), fake 若方差不同则偏离"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"Pixel z-score distribution: z = (x_H - mu(x_L)) / sigma(x_L)\n"
        f"Real should follow N(0,1). Covariate shift: fake deviates.",
        fontsize=12)

    x_range = np.linspace(-5, 5, 300)
    gauss_pdf = (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_range**2)
    bins = np.linspace(-5, 5, 80)

    for ax, gen in zip(axes.flatten(), GENERATORS):
        fz = fake_z_dict[gen]
        ks_stat, ks_pval = ks_dict[gen]
        real_std = real_z.std()
        fake_std = fz.std()
        ax.hist(real_z, bins=bins, density=True, alpha=0.5,
                color="steelblue",
                label=f"Real  std={real_std:.3f}")
        ax.hist(fz, bins=bins, density=True, alpha=0.5,
                color="tomato",
                label=f"Fake  std={fake_std:.3f}")
        ax.plot(x_range, gauss_pdf, "k--", linewidth=1.2, label="N(0,1)")
        ax.set_title(
            f"{SHORT[gen]}  KS={ks_stat:.4f}  p={ks_pval:.2e}",
            fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlim(-5, 5)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_auroc_bars(auroc_dict, save_path):
    """AUROC 柱状图: 越高 = 越容易区分 real vs fake = 协变量漂移越显著"""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(
        "AUROC: NSD score  (fake=positive, real=negative)\n"
        "AUROC > 0.5 means covariate shift is detectable via NSD", fontsize=12)

    gens = list(GENERATORS)
    x = np.arange(len(gens))
    colors = ["tomato" if auroc_dict[g] > 0.6 else "steelblue" for g in gens]
    bars = ax.bar(x, [auroc_dict[g] for g in gens], color=colors, alpha=0.8)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.5,
               label="random baseline (0.5)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[g] for g in gens], rotation=20)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    for bar, g in zip(bars, gens):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{auroc_dict[g]:.3f}",
                ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


# ──────────────────────────
# 主流程
# ──────────────────────────
def main():
    print("=" * 60)
    print("CovariateFlow (简化版) — COCO vs DDA-COCO")
    print(f"device={device}, sigma={SIGMA}, hidden={HIDDEN_CH}")
    print("=" * 60)

    # ── 数据划分 ──────────────────────────────────────
    all_real = sorted(COCO_REAL.glob("*.jpg"))
    random.shuffle(all_real)
    train_paths    = all_real[:N_TRAIN]
    val_real_paths = all_real[N_TRAIN:N_TRAIN + N_VAL_REAL]

    print(f"\n数据: train={len(train_paths)} real, test_real={len(val_real_paths)}")

    # ── 训练 (已有权重则跳过) ─────────────────────────────
    model = ConditionalGaussian().to(device)
    ckpt = OUT / "covflow_model.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"\n加载已有模型: {ckpt}")
    else:
        train(model, train_paths)

    # ── 评估 raw log-likelihood ─────────────────────────
    print("\n评估 log p(x_H | x_L)...")
    real_logp = score_images(model, val_real_paths)
    ref_mean  = float(np.mean(real_logp))
    ref_std   = float(np.std(real_logp))
    print(f"  Real  n={len(real_logp):4d}  mean={ref_mean:.4f}  std={ref_std:.4f}")

    # ── NSD ───────────────────────────────────────────
    # NSD(x) = |log_p(x) - mean_real| / std_real
    # real 图像 NSD ≈ 0, OOD 图像 NSD > 0
    real_nsd   = list(compute_nsd(real_logp, ref_mean, ref_std))
    fake_logp  = {}
    fake_nsd   = {}
    auroc_dict = {}

    for gen in GENERATORS:
        fake_paths = get_fake_paths(gen, N_FAKE)
        logp = score_images(model, fake_paths)
        fake_logp[gen] = logp
        nsd = list(compute_nsd(logp, ref_mean, ref_std))
        fake_nsd[gen]  = nsd

        # AUROC: fake=正类(高NSD=异常), real=负类(低NSD=正常)
        y_true  = [0] * len(real_nsd) + [1] * len(nsd)
        y_score = real_nsd + nsd
        auc = roc_auc_score(y_true, y_score)
        auroc_dict[gen] = auc
        print(f"  {SHORT[gen]:<14}  logp_mean={np.mean(logp):.4f}  "
              f"NSD_mean={np.mean(nsd):.4f}  AUROC={auc:.4f}")

    # ── 可视化 ─────────────────────────────────────────
    print("\n生成图表...")
    plot_nsd_distributions(real_nsd, fake_nsd, OUT / "covflow_nsd_dist.png")
    plot_auroc_bars(auroc_dict, OUT / "covflow_auroc.png")

    # ── 汇总 ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("汇总 — NSD 协变量漂移检测结果")
    print("=" * 60)
    print(f"  Real log-p: mean={ref_mean:.4f}  std={ref_std:.4f}")
    print(f"  (NSD = |log_p - {ref_mean:.4f}| / {ref_std:.4f})")
    print()
    print(f"  {'Generator':<14}  {'logp_fake':>10}  {'NSD_fake':>9}  "
          f"{'AUROC':>8}  {'verdict':>12}")
    print("  " + "-" * 60)
    for gen in GENERATORS:
        lp_mean  = float(np.mean(fake_logp[gen]))
        nsd_mean = float(np.mean(fake_nsd[gen]))
        auc      = auroc_dict[gen]
        if auc > 0.7:
            verdict = "COV SHIFT"
        elif auc > 0.55:
            verdict = "weak signal"
        else:
            verdict = "unclear"
        print(f"  {SHORT[gen]:<14}  {lp_mean:>10.4f}  {nsd_mean:>9.4f}  "
              f"{auc:>8.4f}  {verdict:>12}")

    # 保存数值结果
    results = {
        "real_logp_mean": ref_mean,
        "real_logp_std":  ref_std,
        "generators": {
            gen: {
                "logp_mean": float(np.mean(fake_logp[gen])),
                "logp_std":  float(np.std(fake_logp[gen])),
                "nsd_mean":  float(np.mean(fake_nsd[gen])),
                "auroc":     float(auroc_dict[gen]),
            }
            for gen in GENERATORS
        }
    }
    # ── z-score 分布分析 (逐像素, 移除图像间内容差异) ───────
    print("\n[z-score 分布分析] 采集逐像素标准化残差...")
    real_z = collect_zscores(model, val_real_paths)
    print(f"  Real  n_pixels={len(real_z):,}  "
          f"mean={real_z.mean():.4f}  std={real_z.std():.4f}")

    fake_z_dict = {}
    ks_dict     = {}
    for gen in GENERATORS:
        fake_paths = get_fake_paths(gen, N_FAKE)
        fz = collect_zscores(model, fake_paths)
        fake_z_dict[gen] = fz
        # KS 检验: real_z vs fake_z
        n_sub = min(50000, len(real_z), len(fz))
        rng   = np.random.default_rng(SEED)
        r_sub = rng.choice(real_z, n_sub, replace=False)
        f_sub = rng.choice(fz,     n_sub, replace=False)
        ks_stat, ks_pval = stats.ks_2samp(r_sub, f_sub)
        ks_dict[gen] = (ks_stat, ks_pval)
        # Wasserstein
        wd = stats.wasserstein_distance(r_sub, f_sub)
        print(f"  {SHORT[gen]:<14}  std={fz.std():.4f}  "
              f"KS={ks_stat:.4f}  p={ks_pval:.2e}  W={wd:.5f}")

    plot_zscore_distributions(
        real_z, fake_z_dict, ks_dict,
        OUT / "covflow_zscore_dist.png")

    print("\n[z-score 汇总]")
    print(f"  Real z-score std={real_z.std():.4f}  (期望 ~1.0 if perfectly calibrated)")
    print(f"  {'Generator':<14}  {'z_std':>8}  {'KS_stat':>9}  {'p-value':>12}  "
          f"{'verdict':>12}")
    print("  " + "-" * 60)
    for gen in GENERATORS:
        z_std = fake_z_dict[gen].std()
        ks_s, ks_p = ks_dict[gen]
        if ks_p < 0.001 and abs(z_std - real_z.std()) > 0.02:
            verdict = "COV SHIFT"
        elif ks_p < 0.05:
            verdict = "weak signal"
        else:
            verdict = "unclear"
        print(f"  {SHORT[gen]:<14}  {z_std:>8.4f}  {ks_s:>9.4f}  "
              f"{ks_p:>12.2e}  {verdict:>12}")

    with open(OUT / "covflow_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n结果保存至: {OUT}")
    print("完成.")


if __name__ == "__main__":
    main()
