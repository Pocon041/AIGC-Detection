"""
初步检验 COCO vs DDA-COCO 是否存在协变量漂移 (Covariate Shift).

滤波 (与 CovariateFlow 论文一致):
  low  = gaussian_filter(x, sigma=1)
  high = x - low

三个测试:
  1. LP 边缘分布:   P(X_L) vs P(X̂_L) 是否一致
  2. NPS 对比:       HP 的噪声功率谱 real vs fake
  3. 异方差条件分析:  把像素按 LP 值分 bin, 每个 bin 内比较 HP 分布
                     → 非参数近似 P(X_H | X_L=c) vs P(X̂_H | X̂_L=c)

结论:
  若 LP 边缘一致 + NPS 不同 + 条件 HP 分布不同 → 协变量漂移
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from scipy import stats
from numpy.fft import fft2, fftshift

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

IMG_SIZE = 256
SIGMA    = 8        # 与 CovariateFlow 论文 * 8, 因为论文的图像分辨率为32*32
N_IMAGES = 500      # 每类加载的图像数
N_BINS   = 20       # 异方差分析的 LP 值分 bin 数
SEED     = 42

np.random.seed(SEED)


# ──────────────────────────
# 工具函数
# ──────────────────────────
def load_gray(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
    a = np.array(img, dtype=np.float32) / 255.0
    return 0.2989 * a[..., 0] + 0.5870 * a[..., 1] + 0.1140 * a[..., 2]


def decompose(img, sigma=SIGMA):
    """low = gaussian(img), high = img - low"""
    low = gaussian_filter(img.astype(np.float64), sigma).astype(np.float32)
    return low, (img - low).astype(np.float32)


def compute_nps(high_freq_img):
    """
    计算单张高频残差图的噪声功率谱 (NPS).
    返回 2D 功率谱 (归一化).
    """
    H, W = high_freq_img.shape
    window = np.hanning(H)[:, None] * np.hanning(W)
    windowed = high_freq_img * window
    fft_mag = np.abs(fftshift(fft2(windowed)))
    power = fft_mag ** 2
    return power / (power.sum() + 1e-15)


def radial_average(nps_2d):
    """将 2D NPS 做径向平均, 返回 1D 曲线"""
    H, W = nps_2d.shape
    cy, cx = H // 2, W // 2
    r_max = min(cy, cx)
    y, x = np.ogrid[:H, :W]
    r = np.sqrt((y - cy)**2 + (x - cx)**2).astype(int)
    profile = np.zeros(r_max, np.float64)
    counts  = np.zeros(r_max, np.float64)
    valid = r < r_max
    np.add.at(profile, r[valid], nps_2d[valid])
    np.add.at(counts,  r[valid], 1)
    return (profile / np.where(counts > 0, counts, 1)).astype(np.float32)


def get_pairs(gen, max_n=N_IMAGES):
    pairs = []
    for fp in sorted((DDA_ROOT / gen / "val2017").glob("*.jpg")):
        rp = COCO_REAL / fp.name
        if rp.exists():
            pairs.append((rp, fp))
        if len(pairs) >= max_n:
            break
    return pairs


# ──────────────────────────
# 数据收集
# ──────────────────────────
def collect_all():
    """
    对每个生成器, 加载 N_IMAGES 对 (real, fake),
    收集: LP 像素池, HP 像素池, NPS 径向平均, (LP, HP) 像素对.
    """
    pairs_0 = get_pairs(GENERATORS[0])
    real_paths = [rp for rp, _ in pairs_0]

    # ── 收集 real ──
    print("收集 real 数据...")
    real_lp_pixels = []
    real_hp_pixels = []
    real_nps_list  = []
    real_lp_hp_pairs = []   # (lp_value, hp_value) 像素对, 用于异方差分析

    for rp in tqdm(real_paths, desc="  real", ncols=80, leave=False):
        img = load_gray(rp)
        low, high = decompose(img)
        real_nps_list.append(radial_average(compute_nps(high)))
        # 采样像素
        idx = np.random.choice(IMG_SIZE * IMG_SIZE, 3000, replace=False)
        real_lp_pixels.append(low.ravel()[idx])
        real_hp_pixels.append(high.ravel()[idx])
        real_lp_hp_pairs.append(
            np.stack([low.ravel()[idx], high.ravel()[idx]], axis=1))

    real_lp_pixels  = np.concatenate(real_lp_pixels)
    real_hp_pixels  = np.concatenate(real_hp_pixels)
    real_nps_mean   = np.mean(real_nps_list, axis=0)
    real_lp_hp      = np.concatenate(real_lp_hp_pairs, axis=0)

    # ── 收集每个生成器的 fake ──
    fake_data = {}
    for gen in GENERATORS:
        print(f"收集 {SHORT[gen]}...")
        pairs = get_pairs(gen)
        lp_pix, hp_pix, nps_list, lp_hp_pairs = [], [], [], []
        for _, fp in tqdm(pairs, desc=f"  {SHORT[gen]}", ncols=80, leave=False):
            img = load_gray(fp)
            low, high = decompose(img)
            nps_list.append(radial_average(compute_nps(high)))
            idx = np.random.choice(IMG_SIZE * IMG_SIZE, 3000, replace=False)
            lp_pix.append(low.ravel()[idx])
            hp_pix.append(high.ravel()[idx])
            lp_hp_pairs.append(
                np.stack([low.ravel()[idx], high.ravel()[idx]], axis=1))

        fake_data[gen] = {
            "lp_pixels":  np.concatenate(lp_pix),
            "hp_pixels":  np.concatenate(hp_pix),
            "nps_mean":   np.mean(nps_list, axis=0),
            "lp_hp":      np.concatenate(lp_hp_pairs, axis=0),
        }

    return real_lp_pixels, real_hp_pixels, real_nps_mean, real_lp_hp, fake_data


# ──────────────────────────
# 测试 1: LP 边缘分布
# ──────────────────────────
def test1_lp_marginal(real_lp, fake_data):
    """P(X_L) vs P(X̂_L) — Wasserstein + 直方图"""
    print("\n[测试1] LP 边缘分布 P(X_L) vs P(X̂_L)")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Test 1: LP marginal  P(X_L) vs P(X_hat_L)\n"
                 "Covariate shift expects: similar distributions", fontsize=13)
    bins = np.linspace(0, 1, 60)

    results = {}
    for ax, gen in zip(axes.flatten(), GENERATORS):
        fake_lp = fake_data[gen]["lp_pixels"]
        n = min(50000, len(real_lp), len(fake_lp))
        wd = float(stats.wasserstein_distance(
            real_lp[np.random.choice(len(real_lp), n, replace=False)],
            fake_lp[np.random.choice(len(fake_lp), n, replace=False)]))
        results[gen] = wd

        ax.hist(real_lp, bins=bins, density=True, alpha=0.6,
                color="steelblue", label="Real")
        ax.hist(fake_lp,  bins=bins, density=True, alpha=0.6,
                color="tomato",    label="Fake")
        ax.set_title(f"{SHORT[gen]}  W={wd:.5f}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "test1_lp_marginal.png", dpi=150, bbox_inches="tight")
    plt.close()

    for gen in GENERATORS:
        tag = "OK" if results[gen] < 0.01 else "??"
        print(f"  {SHORT[gen]:<14} W_LP = {results[gen]:.5f}  [{tag}]")
    return results


# ──────────────────────────
# 测试 2: NPS 对比
# ──────────────────────────
def test2_nps(real_nps, fake_data):
    """HP 噪声功率谱 — real vs fake 径向平均曲线"""
    print("\n[测试2] NPS (噪声功率谱) — HP 频域特征")

    freq = np.arange(len(real_nps))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Test 2: Noise Power Spectrum of HP component\n"
                 "Covariate shift expects: NPS curves differ", fontsize=13)

    for ax, gen in zip(axes.flatten(), GENERATORS):
        fake_nps = fake_data[gen]["nps_mean"]
        ax.semilogy(freq, real_nps + 1e-15, color="steelblue",
                    linewidth=1.5, label="Real")
        ax.semilogy(freq, fake_nps + 1e-15, color="tomato",
                    linewidth=1.5, label="Fake")
        # 相对差异
        rel_diff = np.mean(np.abs(fake_nps - real_nps) / (real_nps + 1e-15))
        ax.set_title(f"{SHORT[gen]}  mean|rel_diff|={rel_diff:.3f}", fontsize=9)
        ax.set_xlabel("freq")
        ax.set_ylabel("NPS")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "test2_nps.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  已保存 test2_nps.png")


# ──────────────────────────
# 测试 3: 异方差条件分析
# ──────────────────────────
def test3_heteroscedastic(real_lp_hp, fake_data):
    """
    核心测试: 非参数近似 P(X_H | X_L=c).
    把像素按 LP 值分 N_BINS 个 bin,
    每个 bin 内比较 real 和 fake 的 HP 分布 (std + Wasserstein).
    """
    print(f"\n[测试3] 异方差条件分析 — P(X_H | X_L=c) vs P(X̂_H | X̂_L=c)")
    print(f"  LP 值分 {N_BINS} 个 bin, 每个 bin 内比较 HP 的 std 和 Wasserstein")

    # bin 边界: 按 real LP 的分位数, 保证每 bin 样本量均匀
    bin_edges = np.percentile(real_lp_hp[:, 0],
                              np.linspace(0, 100, N_BINS + 1))

    real_lp_vals = real_lp_hp[:, 0]
    real_hp_vals = real_lp_hp[:, 1]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        f"Test 3: HP std conditioned on LP bin (sigma={SIGMA})\n"
        f"Covariate shift: curves should diverge "
        f"(same LP value, different HP stats)", fontsize=12)

    # 汇总表
    cond_wd_results = {}

    for ax, gen in zip(axes.flatten(), GENERATORS):
        fake_lp_hp = fake_data[gen]["lp_hp"]
        fake_lp_vals = fake_lp_hp[:, 0]
        fake_hp_vals = fake_lp_hp[:, 1]

        bin_centers = []
        real_stds   = []
        fake_stds   = []
        bin_wds     = []

        for i in range(N_BINS):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            center = (lo + hi) / 2

            mask_r = (real_lp_vals >= lo) & (real_lp_vals < hi)
            mask_f = (fake_lp_vals >= lo) & (fake_lp_vals < hi)

            hp_r = real_hp_vals[mask_r]
            hp_f = fake_hp_vals[mask_f]

            if len(hp_r) < 50 or len(hp_f) < 50:
                continue

            bin_centers.append(center)
            real_stds.append(hp_r.std())
            fake_stds.append(hp_f.std())

            n = min(5000, len(hp_r), len(hp_f))
            wd = stats.wasserstein_distance(
                hp_r[np.random.choice(len(hp_r), n, replace=False)],
                hp_f[np.random.choice(len(hp_f), n, replace=False)])
            bin_wds.append(wd)

        bin_centers = np.array(bin_centers)
        real_stds   = np.array(real_stds)
        fake_stds   = np.array(fake_stds)
        bin_wds     = np.array(bin_wds)
        cond_wd_results[gen] = float(bin_wds.mean()) if len(bin_wds) > 0 else 0.0

        ax.plot(bin_centers, real_stds, "o-", color="steelblue",
                label="Real std(HP)", linewidth=1.5)
        ax.plot(bin_centers, fake_stds, "s-", color="tomato",
                label="Fake std(HP)", linewidth=1.5)
        ax.set_title(f"{SHORT[gen]}  mean_cond_W={cond_wd_results[gen]:.5f}",
                     fontsize=9)
        ax.set_xlabel("LP value (bin center)")
        ax.set_ylabel("std(HP)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT / "test3_heteroscedastic.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 条件 Wasserstein 柱状图
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(
        f"Test 3: mean conditional Wasserstein  W(HP_real, HP_fake | LP bin)\n"
        f"This is the non-parametric proxy for "
        f"P(X_H|X_L) vs P(X_hat_H|X_hat_L)", fontsize=11)
    x = np.arange(len(GENERATORS))
    bars = ax.bar(x, [cond_wd_results[g] for g in GENERATORS],
                  color="tomato", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[g] for g in GENERATORS], rotation=20)
    ax.set_ylabel("mean conditional Wasserstein")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "test3_cond_wasserstein.png", dpi=150, bbox_inches="tight")
    plt.close()

    for gen in GENERATORS:
        print(f"  {SHORT[gen]:<14} mean_cond_W = {cond_wd_results[gen]:.5f}")

    return cond_wd_results


# ──────────────────────────
# 主流程
# ──────────────────────────
def main():
    print("="*60)
    print("COCO vs DDA-COCO 协变量漂移初步检验")
    print(f"Gaussian sigma={SIGMA}, N={N_IMAGES}, bins={N_BINS}")
    print("="*60)

    real_lp, real_hp, real_nps, real_lp_hp, fake_data = collect_all()

    lp_results  = test1_lp_marginal(real_lp, fake_data)
    test2_nps(real_nps, fake_data)
    cond_results = test3_heteroscedastic(real_lp_hp, fake_data)

    # ── 汇总 ──
    print("\n" + "="*60)
    print("汇总")
    print("="*60)
    print(f"{'Generator':<14}  {'W_LP':>8}  {'cond_W_HP':>10}  {'ratio':>8}  {'judgment':>10}")
    print("-"*56)
    for gen in GENERATORS:
        w_lp = lp_results[gen]
        w_hp = cond_results[gen]
        ratio = w_hp / (w_lp + 1e-9)
        # 初步判断: LP 一致 (W_LP 小) + 条件 HP 发散 (cond_W 大) → 协变量漂移
        if w_lp < 0.01 and ratio > 2:
            judgment = "COV SHIFT"
        elif w_lp >= 0.01:
            judgment = "SEM SHIFT?"
        else:
            judgment = "unclear"
        print(f"  {SHORT[gen]:<12}  {w_lp:>8.5f}  {w_hp:>10.5f}  "
              f"{ratio:>8.1f}x  {judgment:>10}")

    print(f"\n图表保存至: {OUT}")
    print("完成.")


if __name__ == "__main__":
    main()
