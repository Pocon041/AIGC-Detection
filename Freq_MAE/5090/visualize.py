"""
FreqMAE 核心思路可视化脚本

展示流水线：
  原图 → 频率分离(L/H) → Encoder看L → Decoder预测(μ,σ) → 误差/NLL热力图

默认用法（批量模式）：
  从 GenImage val 目录自动采样，每个生成器输出一张图
  python visualize.py [--n N] [--seed S] [--ckpt CKPT] [--out_dir DIR]

单对调试模式：
  python visualize.py --real PATH --fake PATH [--ckpt CKPT] [--out PNG]
"""

import argparse
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

import config as cfg
from dataset import collect_val_paths
from model import FreqMAE
from losses import image_nll_scores


# ==================== 图像工具 ====================

def load_image(path: str) -> torch.Tensor:
    """加载单张图像，返回归一化到 [-1,1] 的 (1,3,H,W) tensor"""
    img = Image.open(path).convert("RGB")
    transform = T.Compose([
        T.Resize(cfg.IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(cfg.IMG_SIZE),
        T.ToTensor(),
        T.Normalize([0.5] * 3, [0.5] * 3),
    ])
    return transform(img).unsqueeze(0)


def denorm(t: torch.Tensor) -> np.ndarray:
    """[-1,1] tensor -> [0,1] numpy HWC"""
    x = t.squeeze(0).cpu().float()
    x = (x + 1.0) / 2.0
    x = x.clamp(0, 1)
    return x.permute(1, 2, 0).numpy()


def tensor_to_heatmap(t: torch.Tensor, cmap="hot", vmin=None, vmax=None) -> np.ndarray:
    """
    (H, W) 或 (1, H, W) float tensor -> RGBA numpy HWC，用于 imshow 叠加
    """
    arr = t.squeeze().cpu().float().numpy()
    if vmin is None:
        vmin = arr.min()
    if vmax is None:
        vmax = arr.max()
    norm = Normalize(vmin=vmin, vmax=vmax)
    mapper = ScalarMappable(norm=norm, cmap=cmap)
    rgba = mapper.to_rgba(arr)
    return rgba


def unpatchify(patches: torch.Tensor, patch_size: int, img_size: int) -> torch.Tensor:
    """(B, N, P*P*3) -> (B, 3, H, W)"""
    B, N, _ = patches.shape
    P = patch_size
    h = w = img_size // P
    x = patches.reshape(B, h, w, 3, P, P)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(B, 3, h * P, w * P)


def patch_scalar_to_img(patch_scalars: torch.Tensor,
                         patch_size: int, img_size: int) -> torch.Tensor:
    """
    (B, N) patch-level 标量 -> (B, 1, H, W) 上采样图（最近邻）
    """
    B, N = patch_scalars.shape
    h = w = img_size // patch_size
    x = patch_scalars.reshape(B, 1, h, w)
    return F.interpolate(x.float(), size=(img_size, img_size), mode="nearest")


def enhance_highfreq(t: torch.Tensor, percentile: float = 99.0) -> torch.Tensor:
    """
    高频分量数值极小，增强对比度后才能可视化。
    将绝对值 clip 到 percentile，然后做 min-max 归一化到 [-1,1]。
    """
    arr = t.cpu().float()
    vmax = float(np.percentile(arr.abs().numpy(), percentile))
    if vmax < 1e-8:
        vmax = 1.0
    arr = arr.clamp(-vmax, vmax) / vmax  # [-1, 1]
    return arr


# ==================== 前向推理 ====================

@torch.no_grad()
def run_inference(model: FreqMAE, x: torch.Tensor, device: torch.device):
    """
    返回所有中间结果（均在 CPU，未归一化）

    x: (1, 3, H, W) 归一化到 [-1,1]
    """
    x = x.to(device)

    # 频率分离
    L, H = model._freq_decompose(x)

    # 前向（单次，用于可视化中间结果）
    mu, log_sigma, h_gt, mask = model(x)

    # 反 patchify 回图像空间
    mu_img     = unpatchify(mu,              cfg.PATCH_SIZE, cfg.IMG_SIZE)
    sigma_img  = unpatchify(log_sigma.exp(), cfg.PATCH_SIZE, cfg.IMG_SIZE)
    h_gt_img   = unpatchify(h_gt,            cfg.PATCH_SIZE, cfg.IMG_SIZE)

    recon_img  = L + mu_img

    # 误差图（像素级）
    error_img  = (h_gt_img - mu_img).abs()

    # patch 级 NLL（保留空间信息，仅在 masked patches 上有意义）
    sigma = log_sigma.exp()
    nll_per_elem  = 0.5 * ((h_gt - mu) / sigma).pow(2) + log_sigma  # (B,N,D)
    nll_per_patch = nll_per_elem.mean(dim=-1)                         # (B, N)
    # 未 mask 位置置为 NaN 方便可视化（只看被预测的位置）
    nll_vis = nll_per_patch.clone()
    nll_vis[~mask] = float("nan")
    nll_img = patch_scalar_to_img(
        nll_per_patch, cfg.PATCH_SIZE, cfg.IMG_SIZE)                  # (B,1,H,W)

    # patch 级 σ 均值（不确定性）
    sigma_mean_per_patch = log_sigma.exp().mean(dim=-1)               # (B, N)
    sigma_map = patch_scalar_to_img(
        sigma_mean_per_patch, cfg.PATCH_SIZE, cfg.IMG_SIZE)

    # 图像级 NLL 标量：K-mask 平均（与 evaluate.py 一致）
    nll_accum = image_nll_scores(mu, log_sigma, h_gt, mask).item()
    for _ in range(cfg.N_EVAL_MASKS - 1):
        mu2, log_sigma2, h_gt2, mask2 = model(x)
        nll_accum += image_nll_scores(mu2, log_sigma2, h_gt2, mask2).item()
    nll_score = nll_accum / cfg.N_EVAL_MASKS

    return {
        "x":          x.cpu(),
        "L":          L.cpu(),
        "H":          H.cpu(),
        "h_gt_img":   h_gt_img.cpu(),
        "mu_img":     mu_img.cpu(),
        "sigma_img":  sigma_img.cpu(),
        "recon_img":  recon_img.cpu(),
        "error_img":  error_img.cpu(),
        "nll_img":    nll_img.cpu(),
        "sigma_map":  sigma_map.cpu(),
        "nll_score":  nll_score,
    }


# ==================== 绘图常量 ====================

COL_TITLES = [
    "Input x",
    "Low-freq L\n(Encoder input)",
    "High-freq H_gt\n(target)",
    "Predicted mu\n(Decoder output)",
    "Recon L+mu",
    "Uncertainty sigma\n(patch mean)",
    "Error |H-mu|\n(pixel-level)",
    "NLL heatmap\n(brighter=more AI)",
]

N_COLS = len(COL_TITLES)

_BG      = "#1a1a2e"
_CELL_BG = "#0d0d1a"
_SPINE   = "#444466"


# ==================== 单行绘制 ====================

def _style_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor(_CELL_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(_SPINE)


def draw_row(axs, res: dict, row_label: str,
             nll_vmin: float, nll_vmax: float,
             err_vmax: float, sig_vmin: float, sig_vmax: float,
             show_col_titles: bool = False):
    """在一行 axes 中绘制单张图的完整流水线"""

    if show_col_titles:
        for c, title in enumerate(COL_TITLES):
            axs[c].set_title(title, fontsize=7.5, color="white", pad=4)

    # 0: 原图
    axs[0].imshow(denorm(res["x"]))
    axs[0].set_xlabel(f"NLL={res['nll_score']:.3f}", fontsize=7.5, color="white", labelpad=2)

    # 1: 低频 L
    axs[1].imshow(denorm(res["L"]))

    # 2: 高频 H_gt（增强对比度）
    axs[2].imshow(denorm(enhance_highfreq(res["h_gt_img"])))

    # 3: 预测高频 μ（同量级增强）
    axs[3].imshow(denorm(enhance_highfreq(res["mu_img"])))

    # 4: 重建图 L + μ
    axs[4].imshow(denorm(res["recon_img"].clamp(-1, 1)))

    # 5: 不确定性 σ 热力图
    axs[5].imshow(tensor_to_heatmap(res["sigma_map"], cmap="plasma",
                                     vmin=sig_vmin, vmax=sig_vmax))

    # 6: 误差图 |H - μ| 热力图
    axs[6].imshow(tensor_to_heatmap(res["error_img"].mean(dim=1),
                                     cmap="inferno", vmin=0, vmax=err_vmax))

    # 7: NLL 热力图
    axs[7].imshow(tensor_to_heatmap(res["nll_img"],
                                     cmap="hot", vmin=nll_vmin, vmax=nll_vmax))

    # 行标签（左侧 ylabel）
    axs[0].set_ylabel(row_label, fontsize=8.5, fontweight="bold",
                      color="white", labelpad=5)

    for ax in axs:
        _style_ax(ax)


# ==================== 多图合并绘图 ====================

def _collect_range(results_list: list, key: str, percentile: float = 100.0):
    """从多个 result dict 中汇总某个 tensor 字段的全局数值范围"""
    arrays = [r[key].numpy().ravel() for r in results_list]
    flat = np.concatenate(arrays)
    vmin = float(flat.min())
    vmax = float(np.percentile(flat, percentile))
    return vmin, vmax


def make_generator_figure(real_results: list, fake_results: list,
                           gen_name: str, out_path: str):
    """
    生成一个生成器的可视化图：
      - real_results: n 张真实图的推理结果列表
      - fake_results: n 张 AI 图的推理结果列表
      - 共 2n 行 × 8 列，底部汇总 NLL 分数对比
    """
    n_real = len(real_results)
    n_fake = len(fake_results)
    n_total = n_real + n_fake

    all_results = real_results + fake_results

    # 所有行共享同一 colormap 范围，便于跨行对比
    nll_vmin, nll_vmax = _collect_range(all_results, "nll_img", percentile=99)
    _, err_vmax        = _collect_range(
        all_results,
        "error_img",   # mean over channel 后单独处理
        percentile=98,
    )
    # error_img 是 (1,3,H,W)，先 mean channel
    err_flat = np.concatenate([
        r["error_img"].mean(dim=1).numpy().ravel() for r in all_results
    ])
    err_vmax = float(np.percentile(err_flat, 98))

    sig_vmin, sig_vmax = _collect_range(all_results, "sigma_map")

    # ---- 布局 ----
    cell_h = 2.2   # 每行高度（英寸）
    cell_w = 2.1   # 每列宽度（英寸）
    fig_w  = N_COLS * cell_w
    fig_h  = n_total * cell_h + 2.4   # 额外空间留给汇总行

    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(_BG)

    outer = gridspec.GridSpec(
        2, 1, figure=fig,
        height_ratios=[n_total * cell_h, 2.4],
        hspace=0.08,
    )

    # 主面板：2n 行 × 8 列
    main_gs = gridspec.GridSpecFromSubplotSpec(
        n_total, N_COLS,
        subplot_spec=outer[0],
        wspace=0.03, hspace=0.10,
    )

    for row_idx, res in enumerate(all_results):
        axs = [fig.add_subplot(main_gs[row_idx, c]) for c in range(N_COLS)]
        if row_idx == 0:
            label = f"Real #1"
            show_titles = True
        elif row_idx < n_real:
            label = f"Real #{row_idx + 1}"
            show_titles = False
        elif row_idx == n_real:
            label = f"Fake #1"
            show_titles = False
        else:
            label = f"Fake #{row_idx - n_real + 1}"
            show_titles = False

        # real/fake 分隔线（fake 第一行顶部）
        if row_idx == n_real:
            for c in range(N_COLS):
                axs[c].spines["top"].set_edgecolor("#ff6b6b")
                axs[c].spines["top"].set_linewidth(1.8)

        draw_row(axs, res, label,
                 nll_vmin, nll_vmax, err_vmax, sig_vmin, sig_vmax,
                 show_col_titles=show_titles)

    # ---- 汇总行 ----
    summary_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[1],
        wspace=0.4,
    )

    real_scores = [r["nll_score"] for r in real_results]
    fake_scores = [r["nll_score"] for r in fake_results]

    # (a) 分组条形图：每组 = 一个样本编号，两条柱 real/fake
    ax_bar = fig.add_subplot(summary_gs[0, 0])
    ax_bar.set_facecolor(_CELL_BG)
    x_idx = np.arange(max(n_real, n_fake))
    width = 0.35
    bars_r = ax_bar.bar(x_idx[:n_real] - width / 2, real_scores,
                         width, color="#4fc3f7", label="Real", edgecolor="white", linewidth=0.6)
    bars_f = ax_bar.bar(x_idx[:n_fake] + width / 2, fake_scores,
                         width, color="#ef5350", label="Fake", edgecolor="white", linewidth=0.6)
    for bar, s in zip(list(bars_r) + list(bars_f), real_scores + fake_scores):
        ax_bar.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (ax_bar.get_ylim()[1] - ax_bar.get_ylim()[0]) * 0.01,
                    f"{s:.2f}", ha="center", va="bottom", color="white", fontsize=7)
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels([f"#{i+1}" for i in range(len(x_idx))], color="white", fontsize=8)
    ax_bar.tick_params(axis="y", colors="white", labelsize=7)
    ax_bar.legend(fontsize=7, labelcolor="white", facecolor=_CELL_BG,
                  edgecolor=_SPINE, loc="upper right")
    ax_bar.set_title("NLL Score Comparison", color="white", fontsize=8.5)
    for sp in ("bottom", "left"):
        ax_bar.spines[sp].set_color(_SPINE)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    mean_gap = np.mean(fake_scores) - np.mean(real_scores)
    gap_color = "#69f0ae" if mean_gap > 0 else "#ff5252"
    ax_bar.text(0.5, 0.02, f"avg gap = {mean_gap:+.3f}",
                ha="center", va="bottom", transform=ax_bar.transAxes,
                color=gap_color, fontsize=8, fontweight="bold")

    # (b) NLL colorbar
    ax_cb1 = fig.add_subplot(summary_gs[0, 1])
    ax_cb1.set_facecolor(_CELL_BG)
    ax_cb1.axis("off")
    sm_nll = ScalarMappable(norm=Normalize(vmin=nll_vmin, vmax=nll_vmax), cmap="hot")
    sm_nll.set_array([])
    cb1 = fig.colorbar(sm_nll, ax=ax_cb1, orientation="horizontal",
                       fraction=0.6, pad=0.08)
    cb1.ax.tick_params(labelcolor="white", labelsize=7)
    cb1.set_label("NLL", color="white", fontsize=8)
    ax_cb1.set_title("NLL Heatmap Scale", color="white", fontsize=8.5)

    # (c) σ colorbar
    ax_cb2 = fig.add_subplot(summary_gs[0, 2])
    ax_cb2.set_facecolor(_CELL_BG)
    ax_cb2.axis("off")
    sm_sig = ScalarMappable(norm=Normalize(vmin=sig_vmin, vmax=sig_vmax), cmap="plasma")
    sm_sig.set_array([])
    cb2 = fig.colorbar(sm_sig, ax=ax_cb2, orientation="horizontal",
                       fraction=0.6, pad=0.08)
    cb2.ax.tick_params(labelcolor="white", labelsize=7)
    cb2.set_label("sigma", color="white", fontsize=8)
    ax_cb2.set_title("Uncertainty sigma Scale", color="white", fontsize=8.5)

    # 总标题
    fig.suptitle(
        f"FreqMAE Visualization  |  Generator: {gen_name}\n"
        "Encoder sees low-freq L  ->  Decoder predicts (mu, sigma)  ->  NLL measures deviation",
        color="white", fontsize=10, fontweight="bold", y=1.002,
    )

    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  已保存: {out_path}")


# ==================== 模型加载工具 ====================

def load_model(ckpt_path: str, device: torch.device) -> FreqMAE:
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model = FreqMAE().to(device).eval()
    model.load_state_dict(state)
    print(f"checkpoint: epoch={ckpt['epoch']}  nll={ckpt['loss']:.5f}  "
          f"blur_sigma={ckpt.get('blur_sigma', cfg.BLUR_SIGMA)}")
    return model


# ==================== 主程序 ====================

def main():
    parser = argparse.ArgumentParser(description="FreqMAE 核心思路可视化")
    parser.add_argument("--real",    default=None,
                        help="[单对模式] 真实图像路径")
    parser.add_argument("--fake",    default=None,
                        help="[单对模式] AI 生成图像路径")
    parser.add_argument("--ckpt",    default=None,
                        help="checkpoint 路径（默认: experiments/best.pt）")
    parser.add_argument("--out",     default=None,
                        help="[单对模式] 输出 PNG 路径")
    parser.add_argument("--out_dir", default=None,
                        help="[批量模式] 输出目录（默认: vis_output/）")
    parser.add_argument("-n", "--n_samples", type=int, default=3,
                        help="每类随机采样张数（默认: 3）")
    parser.add_argument("--seed",    type=int, default=42,
                        help="随机种子（默认: 42）")
    parser.add_argument("--generators", nargs="+", default=None,
                        help="指定生成器子集（默认: 全部）")
    args = parser.parse_args()

    random.seed(args.seed)

    # ---- checkpoint ----
    ckpt_path = args.ckpt or os.path.join(cfg.EXP_DIR, "best.pt")
    if not os.path.exists(ckpt_path):
        print(f"[错误] checkpoint 不存在: {ckpt_path}")
        print("请先训练模型，或用 --ckpt 指定已有权重文件。")
        sys.exit(1)

    # ---- 设备 ----
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 加载模型 ----
    print(f"加载 checkpoint: {ckpt_path}")
    model = load_model(ckpt_path, device)

    # ============================
    # 单对调试模式
    # ============================
    if args.real and args.fake:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vis_output")
        os.makedirs(out_dir, exist_ok=True)
        out_path = args.out or os.path.join(out_dir, "vis_single.png")

        real_res = run_inference(model, load_image(args.real),  device)
        fake_res = run_inference(model, load_image(args.fake),  device)
        print(f"Real NLL={real_res['nll_score']:.4f}  "
              f"Fake NLL={fake_res['nll_score']:.4f}  "
              f"gap={fake_res['nll_score']-real_res['nll_score']:+.4f}")
        make_generator_figure([real_res], [fake_res], "single pair", out_path)
        return

    # ============================
    # 批量模式：GenImage val 采样
    # ============================
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "vis_output"
    )
    os.makedirs(out_dir, exist_ok=True)

    generators = args.generators or cfg.GENIMAGE_GENERATORS
    n = args.n_samples

    # 逐生成器处理：每个生成器从自己的 val/nature 和 val/ai 各自独立采样
    for i, gen in enumerate(generators):
        real_pool, fake_pool = collect_val_paths(gen)
        if not real_pool:
            print(f"跳过 {gen}：val/nature 目录为空")
            continue
        if not fake_pool:
            print(f"跳过 {gen}：val/ai 目录为空")
            continue

        # real 和 fake 用不同子种子，两者之间彼此独立
        real_rng = random.Random(args.seed + i * 2)
        fake_rng = random.Random(args.seed + i * 2 + 1)
        real_sampled = real_rng.sample(real_pool, min(n, len(real_pool)))
        fake_sampled = fake_rng.sample(fake_pool, min(n, len(fake_pool)))

        print(f"\n[{gen}]  real={len(real_sampled)}  fake={len(fake_sampled)}")

        real_results = [run_inference(model, load_image(p), device) for p in real_sampled]
        fake_results = [run_inference(model, load_image(p), device) for p in fake_sampled]

        real_nlls = [r["nll_score"] for r in real_results]
        fake_nlls = [r["nll_score"] for r in fake_results]
        print(f"  real NLL: mean={np.mean(real_nlls):.4f}  "
              f"fake NLL: mean={np.mean(fake_nlls):.4f}  "
              f"gap={np.mean(fake_nlls)-np.mean(real_nlls):+.4f}")

        out_path = os.path.join(out_dir, f"vis_{gen}.png")
        make_generator_figure(real_results, fake_results, gen, out_path)

    print(f"\n全部完成，图像保存在: {out_dir}")


if __name__ == "__main__":
    main()
