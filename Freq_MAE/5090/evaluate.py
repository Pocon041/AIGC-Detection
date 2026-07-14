"""
FreqMAE 推理评估脚本（5090 版）

输出指标说明
-----------
NLL      负对数似然 (Negative Log-Likelihood)
           公式：0.5*((H_gt - mu)/sigma)^2 + log(sigma)
           意义：模型对该图高频内容的"意外程度"，越高越可能是 AI 图
nll_gap  fake_nll_mean - real_nll_mean
           正值表示信号方向正确（AI 图 NLL 确实更高）
AUROC    ROC 曲线下面积 (Area Under ROC Curve)
           0.5 = 随机猜测，1.0 = 完美区分，越高越好，不依赖阈值
AUPR     精确率-召回率曲线下面积 (Average Precision)
           正类（AI 图）稀少时比 AUROC 更有参考意义，越高越好
ACC      准确率 (Accuracy)
           阈值 = 校准集 NLL 分布拟合高斯后的 95th percentile
           即：允许 5% 的真实图被误判为 AI（设计 FPR = 5%）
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
                   device: torch.device, desc: str = "") -> np.ndarray:
    """
    返回每张图的 NLL 分数 (numpy array)。

    对每张图运行 N_EVAL_MASKS 次不同随机 mask，NLL 取均值。
    这是方案三的核心：多 mask 聚合将点对点映射扩展为点对面映射，
    使 ID 样本（真实图）NLL 方差小、AI 图 NLL 均值偏离更稳定。
    """
    scores = []
    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        nll_accum = None
        for _ in range(cfg.N_EVAL_MASKS):
            mu, log_sigma, h_gt, mask = model(imgs)
            s = image_nll_scores(mu, log_sigma, h_gt, mask).cpu().numpy()
            nll_accum = s if nll_accum is None else nll_accum + s
        scores.append(nll_accum / cfg.N_EVAL_MASKS)
    return np.concatenate(scores)


def make_loader(paths: list) -> DataLoader:
    ds = EvalDataset(paths)
    return DataLoader(
        ds,
        batch_size=cfg.EVAL_BATCH,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )


# ==================== 主评估流程 ====================

def evaluate():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir  = os.path.join(cfg.EXP_DIR, "eval")
    ckpt_path = os.path.join(cfg.EXP_DIR, "best.pt")
    os.makedirs(eval_dir, exist_ok=True)

    # ---- 输出指标说明 ----
    print("=" * 60)
    print("FreqMAE 评估")
    print("-" * 60)
    print("NLL     : 高频内容负对数似然，越高越可能是 AI 图")
    print("nll_gap : fake_nll - real_nll，正值 = 信号方向正确")
    print("AUROC   : ROC 曲线下面积 [0.5=随机, 1.0=完美]")
    print("AUPR    : 精确率-召回率曲线下面积 [越高越好]")
    print("ACC     : 准确率，阈值 = 校准集高斯拟合的 95th pct")
    print("=" * 60)

    # ---- 加载模型 ----
    print(f"\n加载 checkpoint: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model = FreqMAE().to(device).eval()
    model.load_state_dict(state)
    print(f"  epoch={ckpt['epoch']}  nll={ckpt['loss']:.5f}  "
          f"blur_sigma={ckpt.get('blur_sigma', cfg.BLUR_SIGMA)}")

    # ---- 校准集 ----
    calib_cache = os.path.join(eval_dir, "calib_scores.npy")
    if os.path.exists(calib_cache):
        calib_scores = np.load(calib_cache)
        print(f"\n[校准] 加载缓存: {len(calib_scores)} 张")
    else:
        print("\n[校准] 计算校准集分数 (GenImage train/nature)...")
        calib_paths  = collect_calib_paths()
        calib_scores = compute_scores(
            model, make_loader(calib_paths), device, desc="校准集")
        np.save(calib_cache, calib_scores)

    calib_mu  = float(calib_scores.mean())
    calib_std = float(calib_scores.std())
    # 双侧 z 检验：|z| > 1.96 对应 FPR = 5%
    # 截获两种方向的异常：
    #   NLL 过低（AI 图高频太平滑、过于可预测）→ GAN 类
    #   NLL 过高（AI 图高频偏离真实分布）→ 新扩散模型类
    z_thr = norm.ppf(1.0 - cfg.CONFORMAL_ALPHA / 2)   # 1.96
    print(f"  n={len(calib_scores)}  mean={calib_mu:.4f}  "
          f"std={calib_std:.4f}  |z|阈值={z_thr:.3f}")

    def to_z(scores: np.ndarray) -> np.ndarray:
        return np.abs((scores - calib_mu) / calib_std)

    # ---- 逐生成器评估 ----
    results = {}
    valid_gens = [g for g in cfg.GENIMAGE_GENERATORS
                  if any(collect_val_paths(g))]

    gen_bar = tqdm(valid_gens, desc="评估生成器", ncols=100, unit="gen")

    for gen in gen_bar:
        gen_bar.set_description(f"评估 [{gen}]")
        real_paths, fake_paths = collect_val_paths(gen)
        if not real_paths or not fake_paths:
            tqdm.write(f"  跳过 {gen}：路径为空")
            continue

        real_nll = compute_scores(
            model, make_loader(real_paths), device, desc="  real")
        fake_nll = compute_scores(
            model, make_loader(fake_paths), device, desc="  fake")

        # 将 NLL 转换为双侧 |z-score|：越偏离校准集均値越可疑
        real_z = to_z(real_nll)
        fake_z = to_z(fake_nll)

        all_z  = np.concatenate([real_z, fake_z])
        labels = np.array([0] * len(real_z) + [1] * len(fake_z))

        auroc = float(roc_auc_score(labels, all_z))
        aupr  = float(average_precision_score(labels, all_z))

        tp_real = int((real_z <  z_thr).sum())
        tp_fake = int((fake_z >= z_thr).sum())
        acc     = (tp_real + tp_fake) / (len(real_z) + len(fake_z))
        gap     = float(fake_nll.mean() - real_nll.mean())   # 仅供诊断

        results[gen] = {
            "auroc":         round(auroc, 4),
            "aupr":          round(aupr,  4),
            "acc":           round(acc,   4),
            "n_real":        len(real_nll),
            "n_fake":        len(fake_nll),
            "real_nll_mean": round(float(real_nll.mean()), 4),
            "fake_nll_mean": round(float(fake_nll.mean()), 4),
            "nll_gap":       round(gap,  4),
            "real_z_mean":   round(float(real_z.mean()), 4),
            "fake_z_mean":   round(float(fake_z.mean()), 4),
        }

        tqdm.write(
            f"  {gen[:30]:<30} "
            f"AUROC={auroc:.4f}  AUPR={aupr:.4f}  ACC={acc:.4f}  "
            f"gap={gap:+.4f}  z(real)={real_z.mean():.3f}  z(fake)={fake_z.mean():.3f}"
        )

    # ---- 汇总 ----
    if results:
        print("\n" + "=" * 60)
        print("平均结果")
        print("-" * 60)
        summary = {}
        for k in ["auroc", "aupr", "acc", "nll_gap"]:
            vals = [v[k] for v in results.values() if k in v]
            avg  = round(float(np.mean(vals)), 4)
            summary[k] = avg
            print(f"  {k:<10}: {avg:.4f}")
        print("=" * 60)
        results["_mean"] = summary

    out_path = os.path.join(eval_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    evaluate()
