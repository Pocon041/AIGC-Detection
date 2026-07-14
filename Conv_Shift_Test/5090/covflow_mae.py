"""
CovariateFlow + AE 残差版 (5090 优化)

分解方式改为学习型:
  x_L = AE(x)       (重建 = 语义低频近似)
  x_H = x - AE(x)   (残差 = AE 无法捕捉的高频/噪声/伪影)

AE 在真实图上预训练 (30 epoch, L1 loss).
其余 CovariateFlow 框架 (SDL + K 条件 coupling) 不变.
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
from scipy import stats, ndimage
from sklearn.metrics import roc_auc_score

# ──────────────────────────
# 配置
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

IMG_SIZE    = 256
AE_BASE_CH  = 32    # AE 基础通道数
AE_EPOCHS   = 30    # AE 预训练 epoch
AE_LR       = 3e-4
NF_EPOCHS   = 20
NF_LR       = 1e-4
N_COUPLING  = 8
NF_HIDDEN   = 64
MASK_RATIO  = 0.5   # MAE 训练时随机遮蔽比例
PATCH_SIZE  = 32    # 遮蔽块大小 (像素), 256/32=8x8=64 块
BATCH_SIZE  = 32
NUM_WORKERS = 4
N_TRAIN     = 4500
N_VAL_REAL  = 500
N_FAKE      = 500
SEED        = 42

torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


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


class RawImageDataset(torch.utils.data.Dataset):
    """只返回原始灰度图张量 (1, H, W) ∈ [0,1], AE/残差在训练循环里算"""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_gray(self.paths[idx])
        return torch.from_numpy(img).unsqueeze(0)   # (1, H, W)


# ──────────────────────────
# MAE 遮蔽工具
# ──────────────────────────
def apply_block_mask(x, patch_size=PATCH_SIZE, mask_ratio=MASK_RATIO):
    """
    随机遮蔽 patch_size 块的图像区域 (in-place on clone).
    x: (B, 1, H, W), 返回遮蔽后的 x_masked.
    每张图独立随机取一个 mask.
    """
    B, C, H, W = x.shape
    n_h = H // patch_size
    n_w = W // patch_size
    n_patches = n_h * n_w
    n_mask = int(n_patches * mask_ratio)
    x_masked = x.clone()
    for i in range(B):
        idx = torch.randperm(n_patches, device=x.device)[:n_mask]
        for k in idx:
            ph = (k // n_w).item()
            pw = (k  % n_w).item()
            x_masked[i, :,
                     ph*patch_size:(ph+1)*patch_size,
                     pw*patch_size:(pw+1)*patch_size] = 0.0
    return x_masked


# ──────────────────────────
# Masked AE
# ──────────────────────────
class ResidualAE(nn.Module):
    """
    3 级 stride-2 CNN MAE.
    空间维度: 256 → 128 → 64 → 32 (bottleneck)
    训练: 输入为遮蔽 50% patch 的图像, 目标为完整原图 (L1)
    推理: 输入完整图像 (标准 MAE 表现), 残差自然含高频细节/噪声/生成伪影.
    """
    def __init__(self, base_ch=AE_BASE_CH):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, base_ch, 3, 2, 1),      nn.ELU(),   # 256→128
            nn.Conv2d(base_ch, base_ch*2, 3, 2, 1), nn.ELU(), # 128→64
            nn.Conv2d(base_ch*2, base_ch*4, 3, 2, 1), nn.ELU() # 64→32
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(base_ch*4, base_ch*2, 4, 2, 1), nn.ELU(), # 32→64
            nn.ConvTranspose2d(base_ch*2, base_ch,   4, 2, 1), nn.ELU(), # 64→128
            nn.ConvTranspose2d(base_ch,   1,          4, 2, 1), nn.Sigmoid() # 128→256
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(ae, train_paths):
    dataset = RawImageDataset(train_paths)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=True)

    optimizer = optim.Adam(ae.parameters(), lr=AE_LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=AE_EPOCHS)

    n_params = sum(p.numel() for p in ae.parameters())
    print(f"\n预训练 MAE (ResidualAE)  params={n_params/1e3:.1f}K  "
          f"n_train={len(train_paths)}  mask_ratio={MASK_RATIO}  patch={PATCH_SIZE}  epochs={AE_EPOCHS}")

    best_loss, best_state = float("inf"), None
    for epoch in range(1, AE_EPOCHS + 1):
        ae.train()
        total, n_total = 0.0, 0
        for x in loader:
            x = x.to(device, non_blocking=True)
            x_masked = apply_block_mask(x)  # MAE: 遮蔽 50% patch
            x_hat = ae(x_masked)            # 从遮蔽图重建
            loss  = nn.functional.l1_loss(x_hat, x)  # 目标为完整原图
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total   += loss.item() * len(x)
            n_total += len(x)
        scheduler.step()
        avg = total / max(n_total, 1)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  AE epoch {epoch:3d}/{AE_EPOCHS}  L1={avg:.4f}")
        if avg < best_loss:
            best_loss  = avg
            best_state = {k: v.clone() for k, v in ae.state_dict().items()}

    ae.load_state_dict(best_state)
    torch.save(ae.state_dict(), OUT / "covflow_mae_ae.pt")
    print(f"  AE 已保存 (best L1={best_loss:.4f})")


# ──────────────────────────
# CovariateFlow NF
# ──────────────────────────
class CouplingNet(nn.Module):
    """条件仿射 coupling 网络, 输出零初始化 → 初始为恒等映射"""
    def __init__(self, hidden=NF_HIDDEN):
        super().__init__()
        self.conv1 = nn.Conv2d(2, hidden, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.out_s = nn.Conv2d(hidden, 1, 1)
        self.out_t = nn.Conv2d(hidden, 1, 1)
        self.act   = nn.ELU()
        nn.init.zeros_(self.out_s.weight); nn.init.zeros_(self.out_s.bias)
        nn.init.zeros_(self.out_t.weight); nn.init.zeros_(self.out_t.bias)

    def forward(self, z_masked, x_L):
        h = self.act(self.conv1(torch.cat([z_masked, x_L], dim=1)))
        h = self.act(self.conv2(h)) + h
        h = self.act(self.conv3(h)) + h
        return torch.tanh(self.out_s(h)) * 2.0, self.out_t(h)


class SDL(nn.Module):
    """
    Signal-Dependent Layer:
      z_0 = (x_H - mu(x_L)) * exp(-log_sigma(x_L))
    x_L 此处为 AE 重建 x_hat (语义低频).
    """
    def __init__(self, hidden=NF_HIDDEN):
        super().__init__()
        self.conv1 = nn.Conv2d(1, hidden, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden, hidden, 3, 1, 1)
        self.out   = nn.Conv2d(hidden, 2, 1)
        self.act   = nn.ELU()
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x_H, x_L):
        h = self.act(self.conv1(x_L))
        h = self.act(self.conv2(h)) + h
        h = self.act(self.conv3(h)) + h
        out       = self.out(h)
        mu        = out[:, :1]
        log_sigma = out[:, 1:].clamp(-5.0, 5.0)
        z         = (x_H - mu) * torch.exp(-log_sigma)
        log_det   = -log_sigma.sum(dim=[1, 2, 3])
        return z, log_det


class AffineCoupling(nn.Module):
    """棋盘格掩码条件仿射 coupling, parity 交替"""
    def __init__(self, parity, H=IMG_SIZE, W=IMG_SIZE, hidden=NF_HIDDEN):
        super().__init__()
        self.net = CouplingNet(hidden)
        y   = torch.arange(H).unsqueeze(1)
        x   = torch.arange(W).unsqueeze(0)
        mask = ((y + x) % 2 == parity).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer("mask", mask)

    def forward(self, z, x_L):
        mask    = self.mask
        z_cond  = z * mask
        s, t    = self.net(z_cond, x_L)
        s       = s * (1 - mask)
        t       = t * (1 - mask)
        z_out   = z_cond + (1 - mask) * (z * torch.exp(s) + t)
        return z_out, s.sum(dim=[1, 2, 3])


class ConditionalRealNVP(nn.Module):
    """SDL + K 条件仿射 coupling, 建模 P(r | x_hat)"""
    def __init__(self, n_coupling=N_COUPLING, hidden=NF_HIDDEN):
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
        z, log_det = self.encode(x_H, x_L)
        n_pix  = z.shape[2] * z.shape[3]
        log_pz = -0.5 * (z.pow(2) + math.log(2 * math.pi)).sum(dim=[1, 2, 3])
        return (log_pz + log_det) / n_pix


# ──────────────────────────
# NF 训练 (预计算残差, AE 只跑一次)
# ──────────────────────────
@torch.no_grad()
def precompute_residuals(ae, paths):
    """AE 训练完毕后，一次性计算全部 (x_hat, r) 并缓存到 CPU 节省 NF 训练时间"""
    ae.eval()
    x_hats, rs = [], []
    for p in paths:
        img  = load_gray(p)
        x    = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
        x_hat = ae(x)
        x_hats.append(x_hat.cpu())
        rs.append((x - x_hat).cpu())
    return torch.cat(x_hats, 0), torch.cat(rs, 0)   # (N, 1, H, W)


def train_nf(nf, ae, train_paths):
    print("  预计算训练集残差 (AE 只跑一次)...")
    all_x_hat, all_r = precompute_residuals(ae, train_paths)

    dataset = torch.utils.data.TensorDataset(all_x_hat, all_r)
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    optimizer = optim.Adam(nf.parameters(), lr=NF_LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NF_EPOCHS)

    n_params = sum(p.numel() for p in nf.parameters())
    print(f"\n训练 ConditionalRealNVP  params={n_params/1e6:.1f}M  "
          f"n_train={len(train_paths)}  batch={BATCH_SIZE}  epochs={NF_EPOCHS}")

    best_nll = float("inf")
    for epoch in range(1, NF_EPOCHS + 1):
        nf.train()
        total, n_total = 0.0, 0
        for x_hat, r in loader:
            x_hat = x_hat.to(device, non_blocking=True)
            r     = r.to(device, non_blocking=True)
            lp  = nf.log_prob(r, x_hat)
            loss = -lp.mean()
            if not torch.isfinite(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(nf.parameters(), 1.0)
            optimizer.step()
            total   += loss.item() * len(r)
            n_total += len(r)
        scheduler.step()

        avg = total / max(n_total, 1)
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}/{NF_EPOCHS}  NLL={avg:.4f}")
        if avg < best_nll:
            best_nll = avg
            torch.save(nf.state_dict(), OUT / "covflow_mae_nf_best.pt")

    nf.load_state_dict(
        torch.load(OUT / "covflow_mae_nf_best.pt", map_location=device))
    torch.save(nf.state_dict(), OUT / "covflow_mae_nf.pt")
    print(f"  NF 最优模型已保存 (best NLL={best_nll:.4f})")


# ──────────────────────────
# 评估工具
# ──────────────────────────
@torch.no_grad()
def score_images(nf, ae, paths):
    """per-image log p(r | x_hat)"""
    nf.eval(); ae.eval()
    scores = []
    for p in paths:
        try:
            img = load_gray(p)
            x   = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            x_hat = ae(x)
            r     = x - x_hat
            scores.append(nf.log_prob(r, x_hat).item())
        except Exception:
            pass
    return scores


@torch.no_grad()
def collect_zscores(nf, ae, paths):
    """全部像素 z-score, real 应 ~ N(0,1)"""
    nf.eval(); ae.eval()
    zs = []
    for p in paths:
        try:
            img = load_gray(p)
            x   = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            x_hat = ae(x)
            r     = x - x_hat
            z, _  = nf.encode(r, x_hat)
            zs.append(z.cpu().numpy().ravel())
        except Exception:
            pass
    return np.concatenate(zs) if zs else np.array([])


def compute_nsd(scores, ref_mean, ref_std):
    return np.abs(np.array(scores, dtype=np.float64) - ref_mean) / (ref_std + 1e-8)


# ──────────────────────────
# SRM(r): 对重建误差再做高通滤波
# ──────────────────────────
_SRM_KERNELS = {
    "H2":  np.array([[0,0,0],[1,-2,1],[0,0,0]], dtype=np.float32) / 2.0,
    "V2":  np.array([[0,1,0],[0,-2,0],[0,1,0]], dtype=np.float32) / 2.0,
    "D2":  np.array([[1,0,-1],[0,0,0],[-1,0,1]], dtype=np.float32) / 2.0,
    "LAP": np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float32) / 4.0,
    "HP5": np.array([
        [-1, 2,-2, 2,-1],
        [ 2,-6, 8,-6, 2],
        [-2, 8,-12,8,-2],
        [ 2,-6, 8,-6, 2],
        [-1, 2,-2, 2,-1],
    ], dtype=np.float32) / 12.0,
}
_KERNEL_NAMES = list(_SRM_KERNELS.keys())


@torch.no_grad()
def collect_srm_on_residual(ae, paths):
    """
    计算 SRM(r) 的像素级响应池.
    r = x - AE(x) 已是高频残差, SRM(r) 捕捉其空间结构/相关性.
    返回: dict {kernel_name: 1D pixel array}
    """
    ae.eval()
    pools = {n: [] for n in _KERNEL_NAMES}
    for p in paths:
        try:
            img   = load_gray(p)
            x     = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
            x_hat = ae(x)
            r_np  = (x - x_hat).squeeze().cpu().numpy()  # (H, W)
            for name, kern in _SRM_KERNELS.items():
                resp = ndimage.convolve(r_np, kern, mode="reflect")
                pools[name].append(resp.ravel())
        except Exception:
            pass
    return {n: np.concatenate(v) for n, v in pools.items() if v}


# ──────────────────────────
# 可视化
# ──────────────────────────
def plot_nsd_distributions(real_nsd, fake_nsd_dict, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        "NSD = |log p(r|x̂) - mean_real| / std_real  [CovFlow+MAE-Residual]\n"
        "x_H = x - AE(x),  x_L = AE(x)",
        fontsize=11)
    real_arr = np.array(real_nsd)
    all_v = list(real_nsd) + [v for d in fake_nsd_dict.values() for v in d]
    bins = np.linspace(0, np.percentile(all_v, 98), 60)
    for ax, gen in zip(axes.flatten(), GENERATORS):
        fa = np.array(fake_nsd_dict[gen])
        ax.hist(real_arr, bins=bins, density=True, alpha=0.6,
                color="steelblue", label=f"Real  mean={real_arr.mean():.3f}")
        ax.hist(fa, bins=bins, density=True, alpha=0.6,
                color="tomato",    label=f"Fake  mean={fa.mean():.3f}")
        ax.set_title(SHORT[gen], fontsize=10)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {save_path.name}")


def plot_auroc_bars(auroc_dict, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("AUROC (NSD score) — CovFlow+MAE-Residual", fontsize=12)
    gens = list(GENERATORS)
    x    = np.arange(len(gens))
    colors = ["tomato" if auroc_dict[g] > 0.6 else "steelblue" for g in gens]
    bars = ax.bar(x, [auroc_dict[g] for g in gens], color=colors, alpha=0.8)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.5, label="random (0.5)")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[g] for g in gens], rotation=20)
    ax.set_ylabel("AUROC"); ax.set_ylim(0, 1.05); ax.legend(); ax.grid(True, axis="y", alpha=0.3)
    for bar, g in zip(bars, gens):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01,
                f"{auroc_dict[g]:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  已保存: {save_path.name}")


def plot_zscore_distributions(real_z, fake_z_dict, ks_dict, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        "Pixel z-score after NF  |  x_H = x - AE(x)\n"
        "Real z should be ~ N(0,1)",
        fontsize=11)
    x_range   = np.linspace(-5, 5, 300)
    gauss_pdf = np.exp(-0.5 * x_range**2) / np.sqrt(2 * np.pi)
    bins = np.linspace(-5, 5, 80)
    for ax, gen in zip(axes.flatten(), GENERATORS):
        fz = fake_z_dict[gen]; ks_s, ks_p = ks_dict[gen]
        ax.hist(real_z, bins=bins, density=True, alpha=0.5,
                color="steelblue", label=f"Real  std={real_z.std():.3f}")
        ax.hist(fz,     bins=bins, density=True, alpha=0.5,
                color="tomato",    label=f"Fake  std={fz.std():.3f}")
        ax.plot(x_range, gauss_pdf, "k--", linewidth=1.2, label="N(0,1)")
        ax.set_title(f"{SHORT[gen]}  KS={ks_s:.4f}  p={ks_p:.2e}", fontsize=9)
        ax.legend(fontsize=7); ax.set_xlim(-5, 5); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  已保存: {save_path.name}")


def plot_residual_comparison(ae, real_paths, fake_paths_dict, save_path, n_show=3):
    """可视化真实图 vs 生成图的 AE 残差"""
    ae.eval()
    fig_rows = 1 + len(GENERATORS)
    fig, axes = plt.subplots(fig_rows, n_show * 3, figsize=(n_show * 9, fig_rows * 3))
    fig.suptitle("AE 残差对比: 每组 [原图 | 重建 | 残差]", fontsize=12)

    def show_row(ax_row, paths, label):
        shown = 0
        for p in paths:
            if shown >= n_show:
                break
            try:
                img   = load_gray(p)
                x     = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    x_hat = ae(x)
                r = (x - x_hat).squeeze().cpu().numpy()
                i = shown * 3
                ax_row[i].imshow(img, cmap="gray", vmin=0, vmax=1)
                ax_row[i+1].imshow(x_hat.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
                vmax = np.percentile(np.abs(r), 99)
                ax_row[i+2].imshow(r, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                if shown == 0:
                    ax_row[i].set_ylabel(label, fontsize=8)
                for a in ax_row[i:i+3]:
                    a.axis("off")
                shown += 1
            except Exception:
                pass

    show_row(axes[0], real_paths[:n_show*2], "Real")
    for row_idx, gen in enumerate(GENERATORS):
        show_row(axes[row_idx + 1], fake_paths_dict[gen], SHORT[gen])

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  已保存: {save_path.name}")


# ──────────────────────────
# 主流程
# ──────────────────────────
def main():
    print("=" * 60)
    print("CovariateFlow+MAE-Residual (5090) — COCO vs DDA-COCO")
    print(f"device={device}  AE_base_ch={AE_BASE_CH}  "
          f"coupling={N_COUPLING}  batch={BATCH_SIZE}")
    print("=" * 60)

    # ── 数据划分 ──────────────────────────────
    all_real = get_all_real_paths()
    n_total  = len(all_real)
    if n_total >= N_TRAIN + N_VAL_REAL:
        train_real = all_real[:N_TRAIN]
        val_real   = all_real[N_TRAIN:N_TRAIN + N_VAL_REAL]
    else:
        split      = max(1, int(0.8 * n_total))
        train_real = all_real[:split]
        val_real   = all_real[split:]

    print(f"\n数据: train={len(train_real)} real  test_real={len(val_real)}  "
          f"(total={n_total})")

    # ── AE 预训练 (已有则跳过) ──────────────────
    ae = ResidualAE(base_ch=AE_BASE_CH).to(device)
    ae_ckpt = OUT / "covflow_mae_ae.pt"
    if ae_ckpt.exists():
        ae.load_state_dict(torch.load(ae_ckpt, map_location=device))
        print(f"\n加载已有 AE: {ae_ckpt}")
    else:
        train_ae(ae, train_real)
    ae.eval()

    # ── NF 训练 (已有则跳过) ──────────────────
    nf = ConditionalRealNVP(n_coupling=N_COUPLING, hidden=NF_HIDDEN).to(device)
    nf_ckpt = OUT / "covflow_mae_nf.pt"
    if nf_ckpt.exists():
        nf.load_state_dict(torch.load(nf_ckpt, map_location=device))
        print(f"\n加载已有 NF: {nf_ckpt}")
    else:
        train_nf(nf, ae, train_real)

    # ── AE 残差可视化 ──────────────────────────
    print("\n生成 AE 残差对比图...")
    fake_paths_dict = {gen: get_fake_paths(gen) for gen in GENERATORS}
    plot_residual_comparison(
        ae, val_real,
        fake_paths_dict,
        OUT / "mae_residual_comparison.png")

    # ── 评估: per-image log-likelihood ────────
    print("\n评估 log p(r | x̂)...")
    real_logp = score_images(nf, ae, val_real)
    ref_mean  = float(np.mean(real_logp))
    ref_std   = float(np.std(real_logp))
    print(f"  Real  n={len(real_logp):4d}  "
          f"mean={ref_mean:.4f}  std={ref_std:.4f}")

    real_nsd      = list(compute_nsd(real_logp, ref_mean, ref_std))
    real_signed_z = [(lp - ref_mean) / (ref_std + 1e-8) for lp in real_logp]
    fake_logp     = {}
    fake_nsd      = {}
    auroc_dict    = {}
    sauc_dict     = {}
    for gen in GENERATORS:
        logp = score_images(nf, ae, fake_paths_dict[gen])
        fake_logp[gen] = logp
        nsd = list(compute_nsd(logp, ref_mean, ref_std))
        fake_nsd[gen]  = nsd
        y_true  = [0]*len(real_nsd) + [1]*len(nsd)
        y_score = real_nsd + nsd
        auc = roc_auc_score(y_true, y_score)
        auroc_dict[gen] = auc
        # Signed AUROC: (LL - μ_real)/σ_real, 取更好方向
        fake_signed_z = [(lp - ref_mean) / (ref_std + 1e-8) for lp in logp]
        sauc_raw = roc_auc_score(y_true, real_signed_z + fake_signed_z)
        sauc = max(sauc_raw, 1 - sauc_raw)
        sauc_dict[gen] = sauc
        print(f"  {SHORT[gen]:<14}  logp={np.mean(logp):.4f}  "
              f"NSD={np.mean(nsd):.4f}  AUROC_nsd={auc:.4f}  AUROC_s={sauc:.4f}")

    # ── 评估: z-score 分布 ────────────────────
    print("\n采集 z-score 分布 (全部像素)...")
    real_z = collect_zscores(nf, ae, val_real)
    print(f"  Real  n_pixels={len(real_z):,}  "
          f"mean={real_z.mean():.4f}  std={real_z.std():.4f}  "
          f"(完美校准应为 mean=0, std=1)")

    fake_z_dict = {}
    ks_dict     = {}
    rng = np.random.default_rng(SEED)
    for gen in GENERATORS:
        fz = collect_zscores(nf, ae, fake_paths_dict[gen])
        fake_z_dict[gen] = fz
        n_sub = min(500000, len(real_z), len(fz))
        r_sub = rng.choice(real_z, n_sub, replace=False)
        f_sub = rng.choice(fz,     n_sub, replace=False)
        ks_s, ks_p = stats.ks_2samp(r_sub, f_sub)
        ks_dict[gen] = (ks_s, ks_p)
        wd = stats.wasserstein_distance(r_sub, f_sub)
        print(f"  {SHORT[gen]:<14}  std={fz.std():.4f}  "
              f"KS={ks_s:.4f}  p={ks_p:.2e}  W={wd:.5f}")

    # ── 评估: SRM(r) 分布 ─────────────────────
    print("\n采集 SRM(r) 响应分布 (r = x - AE(x))...")
    real_srm_pools = collect_srm_on_residual(ae, val_real)
    print(f"  Real SRM-H2: n_pixels={len(real_srm_pools['H2']):,}  "
          f"std={real_srm_pools['H2'].std():.5f}")

    srm_ks_dict = {}
    for gen in GENERATORS:
        fpaths = fake_paths_dict[gen]
        fake_srm = collect_srm_on_residual(ae, fpaths)
        ks_per = {}
        for name in _KERNEL_NAMES:
            if name not in fake_srm:
                continue
            n_sub = min(500000, len(real_srm_pools[name]), len(fake_srm[name]))
            r_sub = rng.choice(real_srm_pools[name], n_sub, replace=False)
            f_sub = rng.choice(fake_srm[name],       n_sub, replace=False)
            ks_s, ks_p = stats.ks_2samp(r_sub, f_sub)
            ks_per[name] = (float(ks_s), float(ks_p))
        srm_ks_dict[gen] = ks_per
        avg_ks = float(np.mean([v[0] for v in ks_per.values()]))
        print(f"  {SHORT[gen]:<14}  SRM_KS_avg={avg_ks:.5f}  " +
              "  ".join(f"{n}={v[0]:.4f}" for n, v in ks_per.items()))

    # ── 可视化 ─────────────────────────────────
    print("\n生成图表...")
    plot_nsd_distributions(real_nsd, fake_nsd,    OUT / "mae_nsd_dist.png")
    plot_auroc_bars(auroc_dict,                    OUT / "mae_auroc.png")
    plot_zscore_distributions(real_z, fake_z_dict,
                              ks_dict,              OUT / "mae_zscore_dist.png")

    # ── 汇总 ──────────────────────────────────
    print("\n" + "=" * 60)
    print("汇总 — CovariateFlow+MAE-Residual 协变量漂移检测")
    print("=" * 60)
    print(f"  Real log-p:   mean={ref_mean:.4f}  std={ref_std:.4f}")
    print(f"  Real z-score: mean={real_z.mean():.4f}  std={real_z.std():.4f}")
    print()
    print(f"  {'Generator':<14}  {'A_sign':>7}  {'KS_nf':>8}  "
          f"{'KS_srm':>8}  {'verdict':>12}")
    print("  " + "-" * 60)
    for gen in GENERATORS:
        lp_m  = float(np.mean(fake_logp[gen]))
        auc   = auroc_dict[gen]
        sauc  = sauc_dict[gen]
        ks_s, ks_p = ks_dict[gen]
        best_auc = max(auc, sauc)
        if best_auc > 0.7 or ks_p < 0.001:
            verdict = "COV SHIFT"
        elif best_auc > 0.55 or ks_p < 0.05:
            verdict = "weak signal"
        else:
            verdict = "unclear"
        srm_avg = float(np.mean([v[0] for v in srm_ks_dict[gen].values()]))
        print(f"  {SHORT[gen]:<14}  {sauc:>7.4f}  {ks_s:>8.4f}  "
              f"{srm_avg:>8.5f}  {verdict:>12}")

    results = {
        "method": "CovFlow+MAE-Residual",
        "ae_base_ch": AE_BASE_CH,
        "real_logp_mean": ref_mean,
        "real_logp_std":  ref_std,
        "real_z_mean":    float(real_z.mean()),
        "real_z_std":     float(real_z.std()),
        "generators": {
            gen: {
                "logp_mean": float(np.mean(fake_logp[gen])),
                "nsd_mean":  float(np.mean(fake_nsd[gen])),
                "auroc_nsd":  float(auroc_dict[gen]),
                "auroc_signed": float(sauc_dict[gen]),
                "ks_nf_stat": float(ks_dict[gen][0]),
                "ks_nf_pval": float(ks_dict[gen][1]),
                "z_std":      float(fake_z_dict[gen].std()),
                "srm_ks":     {n: v[0] for n, v in srm_ks_dict[gen].items()},
                "srm_ks_avg": float(np.mean([v[0] for v in srm_ks_dict[gen].values()])),
            }
            for gen in GENERATORS
        }
    }
    with open(OUT / "covflow_mae_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n结果保存至: {OUT.resolve()}")
    print("完成.")


if __name__ == "__main__":
    main()
