"""
FreqMAE 推理评估脚本。

流程：
  1. 加载 checkpoint
  2. 在校准集（DIV2K_valid_HR）上计算 NLL 分数，构建 conformal 分布
  3. 对 GenImage-Tiny 7 个生成器 val 集（real + fake）计算 NLL 分数
  4. 报告每个生成器的 AUROC / AUPR / Conformal ACC / Youden ACC

NLL 分数越高 → 模型对高频内容越"意外" → 越可能是 AI 图
"""

import os
import json
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score

import config as cfg
from dataset import EvalDataset, collect_calib_paths, collect_val_paths
from model import FreqMAE
from losses import image_nll_scores


# ==================== 评分计算 ====================

@torch.no_grad()
def compute_scores(model: FreqMAE, loader: DataLoader,
                   device: torch.device) -> np.ndarray:
    """返回每张图的 NLL 分数 (numpy array, shape=(N,))"""
    scores = []
    for imgs in tqdm(loader, ncols=90, leave=False):
        imgs = imgs.to(device, non_blocking=True)
        mu, log_sigma, h_gt = model(imgs)
        s = image_nll_scores(mu, log_sigma, h_gt)
        scores.append(s.cpu().numpy())
    return np.concatenate(scores)


def make_loader(paths: list) -> DataLoader:
    ds = EvalDataset(paths)
    return DataLoader(
        ds,
        batch_size=cfg.EVAL_BATCH,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )


# ==================== 主评估流程 ====================

def evaluate():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = os.path.join(cfg.EXP_DIR, "eval")
    ckpt_path = os.path.join(cfg.EXP_DIR, "best.pt")
    os.makedirs(eval_dir, exist_ok=True)

    # 加载模型
    print(f"加载 checkpoint: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    model = FreqMAE().to(device).eval()
    model.load_state_dict(ckpt["model"])
    print(f"  epoch={ckpt['epoch']}, nll={ckpt['loss']:.5f}, "
          f"blur_sigma={ckpt.get('blur_sigma', cfg.BLUR_SIGMA)}")

    # ---- 校准集 ----
    calib_cache = os.path.join(eval_dir, "calib_scores.npy")
    if os.path.exists(calib_cache):
        calib_scores = np.load(calib_cache)
        print(f"\n加载校准分数缓存: {len(calib_scores)} 张")
    else:
        print("\n计算校准集分数 (GenImage train/nature)...")
        calib_paths  = collect_calib_paths()
        calib_scores = compute_scores(model, make_loader(calib_paths), device)
        np.save(calib_cache, calib_scores)

    calib_mu  = float(calib_scores.mean())
    calib_std = float(calib_scores.std())
    # 双侧 z 检验：|z| > 1.96 对应双侧 FPR = 5%
    # 截获两种方向的异常：NLL 过低（GAN 类平滑）和 NLL 过高（新扩散类偏离）
    z_thr = norm.ppf(1.0 - cfg.CONFORMAL_ALPHA / 2)   # 1.96
    print(f"  校准集: n={len(calib_scores)}, "
          f"mean={calib_mu:.4f}, std={calib_std:.4f}")
    print(f"  双侧 |z| 阈值 (alpha={cfg.CONFORMAL_ALPHA}): {z_thr:.3f}")

    def to_z(scores: np.ndarray) -> np.ndarray:
        return np.abs((scores - calib_mu) / calib_std)

    # ---- 逐生成器评估 ----
    results = {}

    for gen in cfg.GENIMAGE_GENERATORS:
        real_paths, fake_paths = collect_val_paths(gen)
        if not real_paths or not fake_paths:
            print(f"\n跳过 {gen}：路径为空")
            continue

        print(f"\n[{gen}]  real={len(real_paths)}  fake={len(fake_paths)}")

        real_scores = compute_scores(model, make_loader(real_paths), device)
        fake_scores = compute_scores(model, make_loader(fake_paths), device)

        real_z = to_z(real_scores)
        fake_z = to_z(fake_scores)

        all_z  = np.concatenate([real_z, fake_z])
        labels = np.array([0] * len(real_z) + [1] * len(fake_z))

        auroc = float(roc_auc_score(labels, all_z))
        aupr  = float(average_precision_score(labels, all_z))

        tp_real = int((real_z <  z_thr).sum())
        tp_fake = int((fake_z >= z_thr).sum())
        acc     = (tp_real + tp_fake) / (len(real_z) + len(fake_z))
        gap     = float(fake_scores.mean() - real_scores.mean())

        gen_result = {
            "auroc":         round(auroc, 4),
            "aupr":          round(aupr,  4),
            "acc":           round(acc,   4),
            "n_real":        len(real_scores),
            "n_fake":        len(fake_scores),
            "real_nll_mean": round(float(real_scores.mean()), 4),
            "fake_nll_mean": round(float(fake_scores.mean()), 4),
            "nll_gap":       round(gap, 4),
            "real_z_mean":   round(float(real_z.mean()), 4),
            "fake_z_mean":   round(float(fake_z.mean()), 4),
        }
        results[gen] = gen_result

        print(f"  AUROC={auroc:.4f}  AUPR={aupr:.4f}  ACC={acc:.4f}  "
              f"gap={gap:+.4f}  z(real)={real_z.mean():.3f}  z(fake)={fake_z.mean():.3f}")

    # ---- 汇总均值 ----
    if results:
        print("\n=== 平均结果 ===")
        summary = {}
        for k in ["auroc", "aupr", "acc", "nll_gap"]:
            vals = [v[k] for v in results.values() if k in v]
            avg  = round(float(np.mean(vals)), 4)
            summary[k] = avg
            print(f"  {k}: {avg:.4f}")
        results["_mean"] = summary

    out_path = os.path.join(eval_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    evaluate()
