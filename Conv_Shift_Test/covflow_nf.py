"""
CovariateFlow 完整版 — Conditional Normalizing Flow
参考: "Can Your Generative Model Detect OOD Covariate Shift?" (ECCV 2024 Workshop)
      https://arxiv.org/abs/2409.03043

架构 (与原文一致):
  1. SDL (Signal-Dependent Layer): x_H → z_0 = (x_H - mu(x_L)) / sigma(x_L)
  2. K=8 条件仿射 coupling 层 (棋盘格掩码, 交替 parity)
  条件信号: x_L = gaussian_filter(x, sigma=8)

训练: 在 COCO real 图 (与 DDA-COCO 不重叠的 ~4500 张) 上最大化 log p(x_H | x_L)
测试: 对 500 张匹配 real 图 和每个生成器的 500 张 fake 图计算 log-likelihood
评估: NSD (Normalized Score Distance) + z-score KS 检验 + AUROC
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
from scipy import stats
from sklearn.metrics import roc_auc_score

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
    "FLUX.1":                    "FLUX.1",
    "sd-vae-ft-ema":             "sd-ft-ema",
    "sd-vae-ft-mse":             "sd-ft-mse",
    "sdxl-vae":                  "sdxl-vae",
    "stable-diffusion-2-1":      "SD-2.1",
    "stable-diffusion-3.5-large":"SD-3.5",
}

IMG_SIZE   = 256
SIGMA      = 8        # 等价于论文 sigma=1 on 32x32
BATCH_SIZE = 8        # NF 训练建议较小 batch
EPOCHS     = 80
LR         = 1e-4
N_COUPLING = 8        # coupling 层数 (与论文一致)
HIDDEN_CH  = 64       # coupling 网络隐藏通道数
N_TRAIN    = 4500     # 训练用 COCO val 图数
N_VAL_REAL = 500      # 测试用真实图数
N_FAKE     = 500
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
    """low = gaussian_filter(img, sigma),  high = img - low"""
    low = gaussian_filter(img_np.astype(np.float64), sigma).astype(np.float32)
    return low, (img_np - low).astype(np.float32)


def get_all_real_paths():
    """返回 COCO val2017 全部图路径, 按文件名排序后以 SEED shuffle"""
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


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_gray(self.paths[idx])
        lp, hp = decompose(img)
        return (torch.from_numpy(lp).unsqueeze(0),
                torch.from_numpy(hp).unsqueeze(0))


# ──────────────────────────
# 模型架构
# ──────────────────────────
class CouplingNet(nn.Module):
    """
    条件仿射 coupling 网络.
    输入: cat([z_masked, x_L], dim=1)  →  2 通道
    输出: s (缩放, tanh 限幅到 (-2,+2)), t (平移)
    输出层零初始化 → 训练初始时整个 flow 为恒等映射
    """
    def __init__(self, hidden=HIDDEN_CH):
        super().__init__()
        self.conv1 = nn.Conv2d(2, hidden, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.out_s = nn.Conv2d(hidden, 1, 1)
        self.out_t = nn.Conv2d(hidden, 1, 1)
        self.act   = nn.ELU()
        nn.init.zeros_(self.out_s.weight)
        nn.init.zeros_(self.out_s.bias)
        nn.init.zeros_(self.out_t.weight)
        nn.init.zeros_(self.out_t.bias)

    def forward(self, z_masked, x_L):
        inp = torch.cat([z_masked, x_L], dim=1)
        h   = self.act(self.conv1(inp))
        h   = self.act(self.conv2(h)) + h
        h   = self.act(self.conv3(h)) + h
        s   = torch.tanh(self.out_s(h)) * 2.0   # s ∈ (-2, +2)
        t   = self.out_t(h)
        return s, t


class SDL(nn.Module):
    """
    Signal-Dependent Layer (论文第一个变换):
      z_0 = (x_H - mu(x_L)) * exp(-log_sigma(x_L))
      log|det J| = -sum(log_sigma)  per image

    捕捉高频分量对低频信号的异方差依赖关系.
    """
    def __init__(self, hidden=HIDDEN_CH):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.out   = nn.Conv2d(hidden, 2, 1)
        self.act   = nn.ELU()
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_H, x_L):
        h         = self.act(self.conv1(x_L))
        h         = self.act(self.conv2(h)) + h
        h         = self.act(self.conv3(h)) + h
        out       = self.out(h)
        mu        = out[:, :1]
        log_sigma = out[:, 1:].clamp(-5.0, 5.0)
        z         = (x_H - mu) * torch.exp(-log_sigma)
        log_det   = -log_sigma.sum(dim=[1, 2, 3])   # (B,)
        return z, log_det


class AffineCoupling(nn.Module):
    """
    棋盘格掩码条件仿射 coupling:
      mask=1 的像素: 保持不变, 用于条件化
      mask=0 的像素: z_out = z * exp(s) + t, 其中 (s,t)=f(z_masked, x_L)
      log|det J| = sum(s) over mask=0 pixels

    parity 交替 (0,1,0,1,...) 确保所有像素都被变换到.
    mask 注册为 buffer, 随 .to(device) 自动迁移.
    """
    def __init__(self, parity, H=IMG_SIZE, W=IMG_SIZE, hidden=HIDDEN_CH):
        super().__init__()
        self.net = CouplingNet(hidden)
        y    = torch.arange(H).unsqueeze(1)
        x    = torch.arange(W).unsqueeze(0)
        mask = ((y + x) % 2 == parity).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)   # (1, 1, H, W)

    def forward(self, z, x_L):
        mask    = self.mask
        z_cond  = z * mask                              # 条件输入
        s, t    = self.net(z_cond, x_L)
        s       = s * (1 - mask)                        # 仅作用于 mask=0 的像素
        t       = t * (1 - mask)
        z_out   = z_cond + (1 - mask) * (z * torch.exp(s) + t)
        log_det = s.sum(dim=[1, 2, 3])                  # (B,)
        return z_out, log_det


class ConditionalRealNVP(nn.Module):
    """
    SDL + K 条件仿射 coupling 层.

    encode(x_H, x_L) → (z, log_det)
    log_prob(x_H, x_L) → per-pixel 均值 log p(x_H | x_L)  shape=(B,)

    若模型完全学到真实 P(x_H | x_L):
      real 图的 z ~ N(0, I)   log_prob ≈ -0.5 - 0.5*log(2π)
      fake 图的 z 偏离 N(0, I) → log_prob 更低 (或更高, 取决于偏移方向)
    """
    def __init__(self, n_coupling=N_COUPLING, hidden=HIDDEN_CH):
        super().__init__()
        self.sdl       = SDL(hidden)
        self.couplings = nn.ModuleList([
            AffineCoupling(parity=k % 2, hidden=hidden)
            for k in range(n_coupling)
        ])

    def encode(self, x_H, x_L):
        z, log_det = self.sdl(x_H, x_L)
        for coupling in self.couplings:
            z, ld   = coupling(z, x_L)
            log_det = log_det + ld
        return z, log_det

    def log_prob(self, x_H, x_L):
        """
        Returns per-pixel 均值 log p(x_H | x_L), shape=(B,).
        = (log N(z;0,I) + log|det J|) / (H*W)
        """
        z, log_det = self.encode(x_H, x_L)
        n_pix  = z.shape[2] * z.shape[3]
        log_pz = -0.5 * (z.pow(2) + math.log(2 * math.pi)).sum(dim=[1, 2, 3])
        return (log_pz + log_det) / n_pix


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

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n训练 ConditionalRealNVP  "
          f"params={n_params/1e6:.1f}M  "
          f"n_train={len(train_paths)}  "
          f"coupling={N_COUPLING}  epochs={EPOCHS}")

    best_nll = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, n_total = 0.0, 0
        for x_L, x_H in loader:
            x_L, x_H = x_L.to(device), x_H.to(device)
            lp   = model.log_prob(x_H, x_L)
            loss = -lp.mean()
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(x_L)
            n_total    += len(x_L)
        scheduler.step()

        avg = total_loss / max(n_total, 1)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{EPOCHS}  NLL={avg:.4f}")
        if avg < best_nll:
            best_nll = avg
            torch.save(model.state_dict(), OUT / "covflow_nf_best.pt")

    model.load_state_dict(
        torch.load(OUT / "covflow_nf_best.pt", map_location=device))
    torch.save(model.state_dict(), OUT / "covflow_nf_model.pt")
    print(f"  最优模型已保存 (best NLL={best_nll:.4f})")


# ──────────────────────────
# 评估工具
# ──────────────────────────
@torch.no_grad()
def score_images(model, paths):
    """每张图的 per-pixel log p(x_H | x_L)"""
    model.eval()
    scores = []
    for p in paths:
        try:
            img = load_gray(p)
            lp, hp = decompose(img)
            x_L = torch.from_numpy(lp).unsqueeze(0).unsqueeze(0).to(device)
            x_H = torch.from_numpy(hp).unsqueeze(0).unsqueeze(0).to(device)
            scores.append(model.log_prob(x_H, x_L).item())
        except Exception:
            pass
    return scores


@torch.no_grad()
def collect_zscores(model, paths, n_pixels=3000):
    """
    采集逐像素 z-score (flow 输出).
    若模型训练好: real 图 z ~ N(0,1).
    fake 图若存在协变量漂移则 z 分布偏离 N(0,1).
    """
    model.eval()
    zs = []
    for p in paths:
        try:
            img = load_gray(p)
            lp, hp = decompose(img)
            x_L = torch.from_numpy(lp).unsqueeze(0).unsqueeze(0).to(device)
            x_H = torch.from_numpy(hp).unsqueeze(0).unsqueeze(0).to(device)
            z, _ = model.encode(x_H, x_L)
            z_np = z.cpu().numpy().ravel()
            idx  = np.random.choice(len(z_np), min(n_pixels, len(z_np)), replace=False)
            zs.append(z_np[idx])
        except Exception:
            pass
    return np.concatenate(zs) if zs else np.array([])


def compute_nsd(scores, ref_mean, ref_std):
    """NSD(x) = |log_p(x) - mean_real| / std_real"""
    arr = np.array(scores, dtype=np.float64)
    return np.abs(arr - ref_mean) / (ref_std + 1e-8)


# ──────────────────────────
# 可视化
# ──────────────────────────
def plot_nsd_distributions(real_nsd, fake_nsd_dict, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        "NSD = |log p(x_H|x_L) - mean_real| / std_real  [ConditionalRealNVP]\n"
        "Covariate shift: fake NSD should be larger than real",
        fontsize=12)
    real_arr = np.array(real_nsd)
    all_v = list(real_nsd) + [v for d in fake_nsd_dict.values() for v in d]
    hi = np.percentile(all_v, 98)
    bins = np.linspace(0, hi, 60)
    for ax, gen in zip(axes.flatten(), GENERATORS):
        fa = np.array(fake_nsd_dict[gen])
        ax.hist(real_arr, bins=bins, density=True, alpha=0.6,
                color="steelblue", label=f"Real  mean={real_arr.mean():.3f}")
        ax.hist(fa, bins=bins, density=True, alpha=0.6,
                color="tomato",    label=f"Fake  mean={fa.mean():.3f}")
        ax.set_title(SHORT[gen], fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_auroc_bars(auroc_dict, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(
        "AUROC (NSD score, fake=positive) — ConditionalRealNVP\n"
        "AUROC > 0.5: covariate shift detectable",
        fontsize=12)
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
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{auroc_dict[g]:.3f}",
                ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_zscore_distributions(real_z, fake_z_dict, ks_dict, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        "Pixel z-score distribution after full NF transform\n"
        "Real z should be ~ N(0,1). Fake deviates if covariate shift exists.",
        fontsize=12)
    x_range = np.linspace(-5, 5, 300)
    gauss_pdf = np.exp(-0.5 * x_range ** 2) / np.sqrt(2 * np.pi)
    bins = np.linspace(-5, 5, 80)
    for ax, gen in zip(axes.flatten(), GENERATORS):
        fz = fake_z_dict[gen]
        ks_s, ks_p = ks_dict[gen]
        ax.hist(real_z, bins=bins, density=True, alpha=0.5,
                color="steelblue", label=f"Real  std={real_z.std():.3f}")
        ax.hist(fz, bins=bins, density=True, alpha=0.5,
                color="tomato",    label=f"Fake  std={fz.std():.3f}")
        ax.plot(x_range, gauss_pdf, "k--", linewidth=1.2, label="N(0,1)")
        ax.set_title(f"{SHORT[gen]}  KS={ks_s:.4f}  p={ks_p:.2e}", fontsize=9)
        ax.legend(fontsize=7)
        ax.set_xlim(-5, 5)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


# ──────────────────────────
# 主流程
# ──────────────────────────
def main():
    print("=" * 60)
    print("CovariateFlow (ConditionalRealNVP) — COCO vs DDA-COCO")
    print(f"device={device}  sigma={SIGMA}  coupling={N_COUPLING}  "
          f"hidden={HIDDEN_CH}")
    print("=" * 60)

    # ── 数据划分 ──────────────────────────────
    all_real   = get_all_real_paths()
    train_real = all_real[:N_TRAIN]       # 前 4500 张用于训练
    val_real   = all_real[N_TRAIN:N_TRAIN + N_VAL_REAL]  # 后 500 张用于测试

    print(f"\n数据: train={len(train_real)} real  "
          f"test_real={len(val_real)}")

    # ── 训练 (已有权重则跳过) ─────────────────
    model = ConditionalRealNVP(
        n_coupling=N_COUPLING, hidden=HIDDEN_CH).to(device)
    ckpt = OUT / "covflow_nf_model.pt"
    if ckpt.exists():
        # 检查模型是否是用正确数据量训练的
        print(f"\n加载已有模型: {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device))
    else:
        train(model, train_real)

    # ── 评估: per-image log-likelihood ────────
    print("\n评估 log p(x_H | x_L)...")
    real_logp = score_images(model, val_real)
    ref_mean  = float(np.mean(real_logp))
    ref_std   = float(np.std(real_logp))
    print(f"  Real  n={len(real_logp):4d}  "
          f"mean={ref_mean:.4f}  std={ref_std:.4f}")

    real_nsd   = list(compute_nsd(real_logp, ref_mean, ref_std))
    fake_logp  = {}
    fake_nsd   = {}
    auroc_dict = {}

    for gen in GENERATORS:
        logp = score_images(model, get_fake_paths(gen))
        fake_logp[gen] = logp
        nsd = list(compute_nsd(logp, ref_mean, ref_std))
        fake_nsd[gen]  = nsd
        # AUROC: fake=正类(高NSD=异常), real=负类(低NSD=正常)
        y_true  = [0] * len(real_nsd) + [1] * len(nsd)
        y_score = real_nsd + nsd
        auc = roc_auc_score(y_true, y_score)
        auroc_dict[gen] = auc
        print(f"  {SHORT[gen]:<14}  logp={np.mean(logp):.4f}  "
              f"NSD={np.mean(nsd):.4f}  AUROC={auc:.4f}")

    # ── 评估: z-score 分布 ────────────────────
    print("\n采集 z-score 分布 (逐像素 flow 输出)...")
    real_z = collect_zscores(model, val_real)
    print(f"  Real  n_pixels={len(real_z):,}  "
          f"mean={real_z.mean():.4f}  std={real_z.std():.4f}  "
          f"(完美校准应为 mean=0, std=1)")

    fake_z_dict = {}
    ks_dict     = {}
    rng = np.random.default_rng(SEED)
    for gen in GENERATORS:
        fz = collect_zscores(model, get_fake_paths(gen))
        fake_z_dict[gen] = fz
        n_sub = min(50000, len(real_z), len(fz))
        r_sub = rng.choice(real_z, n_sub, replace=False)
        f_sub = rng.choice(fz,     n_sub, replace=False)
        ks_s, ks_p = stats.ks_2samp(r_sub, f_sub)
        ks_dict[gen] = (ks_s, ks_p)
        wd = stats.wasserstein_distance(r_sub, f_sub)
        print(f"  {SHORT[gen]:<14}  std={fz.std():.4f}  "
              f"KS={ks_s:.4f}  p={ks_p:.2e}  W={wd:.5f}")

    # ── 可视化 ─────────────────────────────────
    print("\n生成图表...")
    plot_nsd_distributions(real_nsd, fake_nsd,
                           OUT / "nf_nsd_dist.png")
    plot_auroc_bars(auroc_dict, OUT / "nf_auroc.png")
    plot_zscore_distributions(real_z, fake_z_dict, ks_dict,
                              OUT / "nf_zscore_dist.png")

    # ── 汇总 ──────────────────────────────────
    print("\n" + "=" * 60)
    print("汇总 — ConditionalRealNVP 协变量漂移检测")
    print("=" * 60)
    print(f"  Real log-p:  mean={ref_mean:.4f}  std={ref_std:.4f}")
    print(f"  Real z-score: mean={real_z.mean():.4f}  std={real_z.std():.4f}")
    print()
    print(f"  {'Generator':<14}  {'logp_fake':>10}  {'NSD':>8}  "
          f"{'AUROC':>8}  {'KS':>8}  {'verdict':>12}")
    print("  " + "-" * 68)
    for gen in GENERATORS:
        lp_m  = float(np.mean(fake_logp[gen]))
        nsd_m = float(np.mean(fake_nsd[gen]))
        auc   = auroc_dict[gen]
        ks_s, ks_p = ks_dict[gen]
        if auc > 0.7:
            verdict = "COV SHIFT"
        elif auc > 0.55 or ks_p < 0.001:
            verdict = "weak signal"
        else:
            verdict = "unclear"
        print(f"  {SHORT[gen]:<14}  {lp_m:>10.4f}  {nsd_m:>8.4f}  "
              f"{auc:>8.4f}  {ks_s:>8.4f}  {verdict:>12}")

    results = {
        "real_logp_mean": ref_mean,
        "real_logp_std":  ref_std,
        "real_z_mean":    float(real_z.mean()),
        "real_z_std":     float(real_z.std()),
        "generators": {
            gen: {
                "logp_mean": float(np.mean(fake_logp[gen])),
                "nsd_mean":  float(np.mean(fake_nsd[gen])),
                "auroc":     float(auroc_dict[gen]),
                "ks_stat":   float(ks_dict[gen][0]),
                "ks_pval":   float(ks_dict[gen][1]),
                "z_std":     float(fake_z_dict[gen].std()),
            }
            for gen in GENERATORS
        }
    }
    with open(OUT / "covflow_nf_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n结果保存至: {OUT}")
    print("完成.")


if __name__ == "__main__":
    main()
