"""
Phase 0 GMM: 轨道几何 23D 信号的密度建模评估

流程:
  1. 在 calibration set (real only) 上提取轨道几何信号
  2. 拟合 GMM
  3. 在 Chameleon + GenImage 全部生成器上评估 AUROC
  4. 对比: 单信号 vs GMM 组合

用法:
    python phase0_gmm.py
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

os.environ["OMP_NUM_THREADS"] = "4"

import config as cfg
from dataset import (EvalDataset, collect_calib_paths,
                     collect_chameleon_paths, collect_val_paths)
from model import RDFModel


# ==================== 工具函数 ====================

def extract_signals(model, loader, device):
    """提取轨道几何信号, 返回 dict of numpy arrays"""
    all_signals = {}
    for x in tqdm(loader, desc="提取", ncols=80, leave=False):
        x = x.to(device, non_blocking=True)
        signals = model.compute_orbit_only(x)
        for k, v in signals.items():
            if k not in all_signals:
                all_signals[k] = []
            all_signals[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_signals.items()}


def signals_to_matrix(signals_dict, keys):
    """将 dict of arrays 转为 (N, D) 矩阵"""
    return np.column_stack([signals_dict[k] for k in keys])


def compute_auroc(real_scores, fake_scores):
    """计算 AUROC, 自动处理方向"""
    labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    scores = np.concatenate([real_scores, fake_scores])
    auc = roc_auc_score(labels, scores)
    return max(auc, 1.0 - auc)


def compute_acc(real_scores, fake_scores):
    """以中位数为阈值计算 ACC (取最优方向)"""
    all_scores = np.concatenate([real_scores, fake_scores])
    labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    thr = np.median(all_scores)
    acc1 = ((all_scores >= thr) == labels).mean()
    acc2 = ((all_scores < thr) == labels).mean()
    return max(acc1, acc2)


# ==================== 主流程 ====================

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = RDFModel().to(device)
    model.eval()

    # ---- 1. 校准集: 提取信号 + 拟合 GMM ----
    print("\n[1/3] 提取校准集 (real only) 轨道几何信号...")
    calib_paths = collect_calib_paths()
    max_calib = 3000
    if len(calib_paths) > max_calib:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(calib_paths), max_calib, replace=False)
        calib_paths = [calib_paths[i] for i in idx]
    print(f"  校准集: {len(calib_paths)} 张 real 图像")

    calib_loader = DataLoader(EvalDataset(calib_paths), batch_size=cfg.EVAL_BATCH,
                              num_workers=4, pin_memory=True)
    calib_signals = extract_signals(model, calib_loader, device)

    signal_keys = sorted(calib_signals.keys())
    D = len(signal_keys)
    print(f"  信号维度: {D}")
    print(f"  信号列表: {signal_keys}")

    calib_matrix = signals_to_matrix(calib_signals, signal_keys)

    # 拟合 GMM
    print(f"\n[2/3] 拟合 GMM (K={cfg.GMM_K})...")
    gmm = GaussianMixture(n_components=cfg.GMM_K, covariance_type="full",
                          random_state=42, max_iter=200)
    gmm.fit(calib_matrix)
    print(f"  GMM 拟合完成, BIC={gmm.bic(calib_matrix):.1f}")

    # 校准集自身的 NLL 分布 (参考)
    calib_nll = -gmm.score_samples(calib_matrix)
    print(f"  校准集 NLL: mean={calib_nll.mean():.2f}, std={calib_nll.std():.2f}")

    # ---- 3. 评估 ----
    print(f"\n[3/3] 评估...")
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    all_results = {}

    # 评估函数
    def evaluate_one(real_paths, fake_paths, name):
        max_n = 500
        if len(real_paths) > max_n:
            real_paths = real_paths[:max_n]
        if len(fake_paths) > max_n:
            fake_paths = fake_paths[:max_n]

        if len(real_paths) == 0 or len(fake_paths) == 0:
            print(f"  [{name}] 数据不足, 跳过")
            return None

        real_loader = DataLoader(EvalDataset(real_paths), batch_size=cfg.EVAL_BATCH,
                                 num_workers=4, pin_memory=True)
        fake_loader = DataLoader(EvalDataset(fake_paths), batch_size=cfg.EVAL_BATCH,
                                 num_workers=4, pin_memory=True)

        real_signals = extract_signals(model, real_loader, device)
        fake_signals = extract_signals(model, fake_loader, device)

        # 单信号 AUROC
        single_aucs = {}
        for k in signal_keys:
            single_aucs[k] = compute_auroc(real_signals[k], fake_signals[k])

        # GMM 组合
        real_mat = signals_to_matrix(real_signals, signal_keys)
        fake_mat = signals_to_matrix(fake_signals, signal_keys)
        real_nll = -gmm.score_samples(real_mat)
        fake_nll = -gmm.score_samples(fake_mat)
        gmm_auc = compute_auroc(real_nll, fake_nll)
        gmm_acc = compute_acc(real_nll, fake_nll)

        # Top 5 单信号
        top5 = sorted(single_aucs.items(), key=lambda x: x[1], reverse=True)[:5]

        print(f"\n  {'='*60}")
        print(f"  [{name}] real={len(real_paths)}, fake={len(fake_paths)}")
        print(f"  {'='*60}")
        print(f"  GMM-{D}D  AUROC={gmm_auc:.4f}  ACC={gmm_acc:.4f}")
        print(f"  Top 5 单信号:")
        for k, auc in top5:
            print(f"    {k:30s}  AUROC={auc:.4f}")

        result = {
            "gmm_auroc": gmm_auc,
            "gmm_acc":   gmm_acc,
            "top5":      {k: auc for k, auc in top5},
            "all":       single_aucs,
            "n_real":    len(real_paths),
            "n_fake":    len(fake_paths),
        }
        return result

    # Chameleon
    real_p, fake_p = collect_chameleon_paths()
    if real_p and fake_p:
        res = evaluate_one(real_p, fake_p, "Chameleon")
        if res:
            all_results["Chameleon"] = res

    # GenImage 全部生成器
    for gen in cfg.GENIMAGE_GENERATORS:
        try:
            real_p, fake_p = collect_val_paths(gen)
            short = gen.replace("imagenet_", "")
            res = evaluate_one(real_p, fake_p, f"GenImage-{short}")
            if res:
                all_results[gen] = res
        except Exception as e:
            print(f"  跳过 {gen}: {e}")

    # ---- 汇总 ----
    print(f"\n{'='*70}")
    print(f"  Phase 0 GMM 汇总 ({D}D 轨道几何)")
    print(f"{'='*70}")
    print(f"  {'数据集':<35s}  {'GMM AUROC':>10s}  {'GMM ACC':>8s}  {'Best单信号':>10s}")
    print(f"  {'-'*70}")

    for name, res in all_results.items():
        best_single = max(res["all"].values())
        short = name.replace("imagenet_", "") if name.startswith("imagenet_") else name
        print(f"  {short:<35s}  {res['gmm_auroc']:>10.4f}  {res['gmm_acc']:>8.4f}  {best_single:>10.4f}")

    # 平均
    if all_results:
        avg_gmm = np.mean([r["gmm_auroc"] for r in all_results.values()])
        avg_best = np.mean([max(r["all"].values()) for r in all_results.values()])
        print(f"  {'-'*70}")
        print(f"  {'平均':<35s}  {avg_gmm:>10.4f}  {'':>8s}  {avg_best:>10.4f}")

    # 保存
    save_path = os.path.join(cfg.EXP_DIR, "phase0_gmm_results.json")
    serializable = {}
    for name, res in all_results.items():
        serializable[name] = {
            "gmm_auroc": float(res["gmm_auroc"]),
            "gmm_acc":   float(res["gmm_acc"]),
            "top5":      {k: float(v) for k, v in res["top5"].items()},
            "n_real":    res["n_real"],
            "n_fake":    res["n_fake"],
        }
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  结果已保存: {save_path}")


if __name__ == "__main__":
    main()
