"""
MLFD v0: Multi-Layer Feature Density (Mahalanobis 基线)

对 DINOv2 每个 hook 层独立计算 Mahalanobis 距离, 组合为检测分数。
不需要任何训练, 只在 calib set 上拟合均值+协方差。

用法:
    python eval_mlfd.py
    python eval_mlfd.py --pca_dim 256
    python eval_mlfd.py --layers 2 5 8 11
"""

import argparse
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.decomposition import PCA
from tqdm import tqdm

os.environ["OMP_NUM_THREADS"] = "4"

import config as cfg
from dataset import (EvalDataset, collect_calib_paths,
                     collect_chameleon_paths, collect_val_paths)
from model import Backbone

# ==================== 特征提取 ====================

@torch.no_grad()
def extract_features(backbone, loader, device, layers):
    """
    提取指定层的 mean-pooled 特征。
    返回: dict {layer_idx: np.array (N, 768)}
    """
    all_feats = {k: [] for k in layers}
    for x in tqdm(loader, desc="提取", ncols=80, leave=False):
        x = x.to(device, non_blocking=True)
        feats = backbone(x)
        for k in layers:
            g = feats[k].mean(dim=1)  # (B, 768)
            all_feats[k].append(g.cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_feats.items()}


# ==================== Mahalanobis 密度模型 ====================

class LayerDensity:
    """单层 Mahalanobis 密度模型, 可选 PCA 降维"""

    def __init__(self, layer_idx, pca_dim=None):
        self.layer_idx = layer_idx
        self.pca_dim = pca_dim
        self.pca = None
        self.mean = None
        self.precision = None  # Σ^{-1}
        self.dim = None

    def fit(self, X):
        """X: (N, D)"""
        if self.pca_dim is not None and self.pca_dim < X.shape[1]:
            self.pca = PCA(n_components=self.pca_dim, random_state=42)
            X = self.pca.fit_transform(X)
            var_explained = self.pca.explained_variance_ratio_.sum()
            print(f"    Layer {self.layer_idx}: PCA {X.shape[1]}D, "
                  f"方差保留={var_explained:.4f}")
        else:
            print(f"    Layer {self.layer_idx}: 全维度 {X.shape[1]}D")

        self.dim = X.shape[1]
        self.mean = X.mean(axis=0)

        X_centered = X - self.mean
        cov = (X_centered.T @ X_centered) / (len(X) - 1)

        # 正则化: 加小对角项防止奇异
        reg = 1e-6 * np.eye(self.dim)
        cov += reg

        self.precision = np.linalg.inv(cov)
        return self

    def score(self, X):
        """返回 Mahalanobis 距离 (越大越异常)"""
        if self.pca is not None:
            X = self.pca.transform(X)
        diff = X - self.mean
        # d = diff @ Σ^{-1} @ diff^T 的对角线
        maha = np.sum(diff @ self.precision * diff, axis=1)
        return maha


# ==================== 评估工具 ====================

def compute_metrics(real_scores, fake_scores):
    labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    scores = np.concatenate([real_scores, fake_scores])
    auc = roc_auc_score(labels, scores)
    if auc < 0.5:
        scores = -scores
        auc = 1.0 - auc
    ap = average_precision_score(labels, scores)
    thr = np.median(scores)
    acc = max(((scores >= thr) == labels).mean(),
              ((scores < thr) == labels).mean())
    return {"auroc": auc, "aupr": ap, "acc": acc}


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="Hook 层 (默认: config 中的 HOOK_LAYERS)")
    parser.add_argument("--pca_dim", type=int, default=None,
                        help="PCA 降维维度 (默认: 不降维)")
    parser.add_argument("--max_calib", type=int, default=3000)
    parser.add_argument("--max_eval", type=int, default=500)
    args = parser.parse_args()

    layers = args.layers or cfg.HOOK_LAYERS
    layers = sorted(layers)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Hook 层: {layers}")
    print(f"PCA: {args.pca_dim or '不降维'}")

    backbone = Backbone().to(device)
    backbone.eval()

    # ---- 1. 校准集 ----
    print(f"\n[1/3] 校准集特征提取...")
    calib_paths = collect_calib_paths()
    if len(calib_paths) > args.max_calib:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(calib_paths), args.max_calib, replace=False)
        calib_paths = [calib_paths[i] for i in idx]
    print(f"  校准集: {len(calib_paths)} 张 real")

    calib_loader = DataLoader(EvalDataset(calib_paths), batch_size=cfg.EVAL_BATCH,
                              num_workers=4, pin_memory=True)
    calib_feats = extract_features(backbone, calib_loader, device, layers)

    # ---- 2. 拟合密度模型 ----
    print(f"\n[2/3] 拟合 Mahalanobis 密度模型...")
    densities = {}
    for k in layers:
        d = LayerDensity(k, pca_dim=args.pca_dim)
        d.fit(calib_feats[k])
        # 校准集自身分数 (参考)
        calib_scores = d.score(calib_feats[k])
        print(f"    校准集 Maha: mean={calib_scores.mean():.1f}, "
              f"std={calib_scores.std():.1f}")
        densities[k] = d

    # ---- 3. 评估 ----
    print(f"\n[3/3] 评估...")
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    all_results = {}

    def evaluate_one(real_paths, fake_paths, name):
        if len(real_paths) > args.max_eval:
            real_paths = real_paths[:args.max_eval]
        if len(fake_paths) > args.max_eval:
            fake_paths = fake_paths[:args.max_eval]
        if not real_paths or not fake_paths:
            return None

        real_loader = DataLoader(EvalDataset(real_paths), batch_size=cfg.EVAL_BATCH,
                                 num_workers=4, pin_memory=True)
        fake_loader = DataLoader(EvalDataset(fake_paths), batch_size=cfg.EVAL_BATCH,
                                 num_workers=4, pin_memory=True)

        real_feats = extract_features(backbone, real_loader, device, layers)
        fake_feats = extract_features(backbone, fake_loader, device, layers)

        result = {"n_real": len(real_paths), "n_fake": len(fake_paths)}

        # 每层单独的 Mahalanobis
        per_layer_real = {}
        per_layer_fake = {}
        for k in layers:
            r = densities[k].score(real_feats[k])
            f = densities[k].score(fake_feats[k])
            per_layer_real[k] = r
            per_layer_fake[k] = f
            m = compute_metrics(r, f)
            result[f"layer_{k}"] = m

        # 多层组合: 直接求和
        combined_real = sum(per_layer_real[k] for k in layers)
        combined_fake = sum(per_layer_fake[k] for k in layers)
        result["combined_sum"] = compute_metrics(combined_real, combined_fake)

        # 多层组合: z-score 归一化后求和
        # 用 real 的均值/标准差归一化 (避免偷看 fake)
        znorm_real = np.zeros(len(real_paths))
        znorm_fake = np.zeros(len(fake_paths))
        for k in layers:
            r = per_layer_real[k]
            f = per_layer_fake[k]
            mu = r.mean()
            std = r.std() + 1e-8
            znorm_real += (r - mu) / std
            znorm_fake += (f - mu) / std
        result["combined_znorm"] = compute_metrics(znorm_real, znorm_fake)

        # 多层组合: max
        stack_real = np.stack([per_layer_real[k] for k in layers], axis=1)
        stack_fake = np.stack([per_layer_fake[k] for k in layers], axis=1)
        result["combined_max"] = compute_metrics(stack_real.max(axis=1),
                                                  stack_fake.max(axis=1))

        # 打印
        print(f"\n  {'='*70}")
        print(f"  [{name}] real={len(real_paths)}, fake={len(fake_paths)}")
        print(f"  {'='*70}")
        for k in layers:
            m = result[f"layer_{k}"]
            print(f"  Layer {k:2d}       AUROC={m['auroc']:.4f}  "
                  f"AUPR={m['aupr']:.4f}  ACC={m['acc']:.4f}")
        for comb in ["combined_sum", "combined_znorm", "combined_max"]:
            m = result[comb]
            tag = comb.replace("combined_", "")
            print(f"  Multi-{tag:5s}  AUROC={m['auroc']:.4f}  "
                  f"AUPR={m['aupr']:.4f}  ACC={m['acc']:.4f}")

        return result

    # Chameleon
    rp, fp = collect_chameleon_paths()
    if rp and fp:
        res = evaluate_one(rp, fp, "Chameleon")
        if res:
            all_results["Chameleon"] = res

    # GenImage
    for gen in cfg.GENIMAGE_GENERATORS:
        try:
            rp, fp = collect_val_paths(gen)
            short = gen.replace("imagenet_", "")
            res = evaluate_one(rp, fp, f"GenImage-{short}")
            if res:
                all_results[gen] = res
        except Exception as e:
            print(f"  跳过 {gen}: {e}")

    # ---- 汇总 ----
    print(f"\n{'='*80}")
    print(f"  MLFD v0 汇总  (Mahalanobis, layers={layers}, pca={args.pca_dim or 'full'})")
    print(f"{'='*80}")

    header = f"  {'数据集':<28s}"
    for k in layers:
        header += f"  {'L'+str(k):>6s}"
    header += f"  {'SUM':>7s}  {'ZNORM':>7s}  {'MAX':>7s}"
    print(header)
    print(f"  {'-'*80}")

    sum_list, znorm_list, max_list = [], [], []
    per_layer_lists = {k: [] for k in layers}

    for name, res in all_results.items():
        short = name.replace("imagenet_", "") if name.startswith("imagenet_") else name
        line = f"  {short:<28s}"
        for k in layers:
            a = res[f"layer_{k}"]["auroc"]
            per_layer_lists[k].append(a)
            line += f"  {a:>6.4f}"
        s = res["combined_sum"]["auroc"]
        z = res["combined_znorm"]["auroc"]
        mx = res["combined_max"]["auroc"]
        sum_list.append(s)
        znorm_list.append(z)
        max_list.append(mx)
        line += f"  {s:>7.4f}  {z:>7.4f}  {mx:>7.4f}"
        print(line)

    if sum_list:
        print(f"  {'-'*80}")
        line = f"  {'平均':<28s}"
        for k in layers:
            line += f"  {np.mean(per_layer_lists[k]):>6.4f}"
        line += (f"  {np.mean(sum_list):>7.4f}  "
                 f"{np.mean(znorm_list):>7.4f}  "
                 f"{np.mean(max_list):>7.4f}")
        print(line)

    # 保存
    save_path = os.path.join(cfg.EXP_DIR, "mlfd_results.json")
    serializable = {}
    for name, res in all_results.items():
        entry = {}
        for k in layers:
            entry[f"layer_{k}"] = {kk: float(vv) for kk, vv in res[f"layer_{k}"].items()}
        for comb in ["combined_sum", "combined_znorm", "combined_max"]:
            entry[comb] = {kk: float(vv) for kk, vv in res[comb].items()}
        entry["n_real"] = res["n_real"]
        entry["n_fake"] = res["n_fake"]
        serializable[name] = entry
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  结果已保存: {save_path}")


if __name__ == "__main__":
    main()
