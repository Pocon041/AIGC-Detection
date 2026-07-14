"""
MLFD v0.5: k-NN 密度估计对照实验

与 Mahalanobis (高斯) 对比, 诊断瓶颈是:
  (A) 高斯假设错误 → k-NN >> Maha → 值得上 NF
  (B) mean-pool 特征本身不够 → k-NN ≈ Maha → 需要换特征

同时测试:
  - mean-pooled 全局特征 (768D)
  - patch-level k-NN (每个 patch 独立评分, 聚合为图像分数)

用法:
    python eval_mlfd_knn.py
    python eval_mlfd_knn.py --k 5 --pca_dim 128
"""

import argparse
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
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
def extract_global_features(backbone, loader, device, layers):
    """提取 mean-pooled 全局特征 (N, 768)"""
    all_feats = {k: [] for k in layers}
    for x in tqdm(loader, desc="全局特征", ncols=80, leave=False):
        x = x.to(device, non_blocking=True)
        feats = backbone(x)
        for k in layers:
            g = feats[k].mean(dim=1)
            all_feats[k].append(g.cpu())
    return {k: torch.cat(v).numpy() for k, v in all_feats.items()}


@torch.no_grad()
def extract_patch_features(backbone, loader, device, layers):
    """提取 patch 级特征 (N, 256, 768)"""
    all_feats = {k: [] for k in layers}
    for x in tqdm(loader, desc="Patch特征", ncols=80, leave=False):
        x = x.to(device, non_blocking=True)
        feats = backbone(x)
        for k in layers:
            all_feats[k].append(feats[k].cpu())
    return {k: torch.cat(v).numpy() for k, v in all_feats.items()}


# ==================== k-NN 密度 ====================

def knn_scores(calib_feats, test_feats, k=5):
    """
    计算 test 样本到 calib 的 k-NN 距离 (L2)。
    calib_feats: (M, D), test_feats: (N, D)
    返回: (N,) 平均 k-NN 距离
    """
    # 用 torch 加速距离计算
    calib_t = torch.from_numpy(calib_feats).float()
    test_t  = torch.from_numpy(test_feats).float()

    # 归一化后用余弦距离 (更稳定)
    calib_t = F.normalize(calib_t, dim=1)
    test_t  = F.normalize(test_t, dim=1)

    scores = []
    batch_size = 200
    for i in range(0, len(test_t), batch_size):
        batch = test_t[i:i+batch_size]
        # 余弦相似度 → 距离
        sim = batch @ calib_t.T  # (batch, M)
        dist = 1.0 - sim
        topk_dist, _ = dist.topk(k, dim=1, largest=False)
        scores.append(topk_dist.mean(dim=1).numpy())

    return np.concatenate(scores)


def patch_knn_scores(calib_patches, test_patches, k=5, max_calib_patches=50000):
    """
    Patch 级 k-NN: 对每个 patch 计算到 calib patches 的 k-NN 距离,
    然后聚合为图像级分数。

    calib_patches: (M, N_patches, D)
    test_patches:  (N, N_patches, D)
    返回: dict of (N,) arrays (mean, q90, max 聚合)
    """
    M, P, D = calib_patches.shape
    N = test_patches.shape[0]

    # 展平 calib patches, 随机采样控制规模
    calib_flat = calib_patches.reshape(-1, D)
    if len(calib_flat) > max_calib_patches:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(calib_flat), max_calib_patches, replace=False)
        calib_flat = calib_flat[idx]

    calib_t = torch.from_numpy(calib_flat).float()
    calib_t = F.normalize(calib_t, dim=1)

    all_patch_scores = []
    batch_size = 50
    for i in tqdm(range(0, N, batch_size), desc="Patch-kNN", ncols=80, leave=False):
        batch = test_patches[i:i+batch_size]  # (B, P, D)
        B = batch.shape[0]
        flat = batch.reshape(-1, D)           # (B*P, D)
        flat_t = torch.from_numpy(flat).float()
        flat_t = F.normalize(flat_t, dim=1)

        # 分块计算避免 OOM
        chunk_scores = []
        for j in range(0, len(flat_t), 500):
            chunk = flat_t[j:j+500]
            sim = chunk @ calib_t.T
            dist = 1.0 - sim
            topk_dist, _ = dist.topk(k, dim=1, largest=False)
            chunk_scores.append(topk_dist.mean(dim=1))
        patch_dists = torch.cat(chunk_scores).reshape(B, P)  # (B, P)
        all_patch_scores.append(patch_dists.numpy())

    all_patch_scores = np.concatenate(all_patch_scores, axis=0)  # (N, P)

    return {
        "mean": all_patch_scores.mean(axis=1),
        "q90":  np.quantile(all_patch_scores, 0.9, axis=1),
        "max":  all_patch_scores.max(axis=1),
        "std":  all_patch_scores.std(axis=1),
    }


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
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--k", type=int, default=5, help="k-NN 的 k 值")
    parser.add_argument("--pca_dim", type=int, default=None)
    parser.add_argument("--max_calib", type=int, default=3000)
    parser.add_argument("--max_eval", type=int, default=500)
    parser.add_argument("--no_patch", action="store_true", help="跳过 patch 级分析")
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
    print(f"Hook 层: {layers}, k={args.k}, PCA={args.pca_dim or 'None'}")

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

    calib_global = extract_global_features(backbone, calib_loader, device, layers)

    calib_patch = None
    if not args.no_patch:
        calib_loader2 = DataLoader(EvalDataset(calib_paths), batch_size=cfg.EVAL_BATCH,
                                   num_workers=4, pin_memory=True)
        calib_patch = extract_patch_features(backbone, calib_loader2, device, layers)

    # PCA (可选)
    pcas = {}
    if args.pca_dim:
        for k in layers:
            pca = PCA(n_components=args.pca_dim, random_state=42)
            calib_global[k] = pca.fit_transform(calib_global[k])
            pcas[k] = pca
            print(f"  Layer {k}: PCA → {args.pca_dim}D, "
                  f"方差={pca.explained_variance_ratio_.sum():.4f}")

    print(f"\n[2/3] 校准完成")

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

        real_global = extract_global_features(backbone, real_loader, device, layers)
        fake_global = extract_global_features(backbone, fake_loader, device, layers)

        # PCA 变换
        if args.pca_dim:
            for k in layers:
                real_global[k] = pcas[k].transform(real_global[k])
                fake_global[k] = pcas[k].transform(fake_global[k])

        result = {"n_real": len(real_paths), "n_fake": len(fake_paths)}

        # --- Global k-NN ---
        per_layer_real_knn = {}
        per_layer_fake_knn = {}
        for k in layers:
            r = knn_scores(calib_global[k], real_global[k], args.k)
            f = knn_scores(calib_global[k], fake_global[k], args.k)
            per_layer_real_knn[k] = r
            per_layer_fake_knn[k] = f
            m = compute_metrics(r, f)
            result[f"knn_L{k}"] = m

        # 多层组合
        sum_r = sum(per_layer_real_knn[k] for k in layers)
        sum_f = sum(per_layer_fake_knn[k] for k in layers)
        result["knn_sum"] = compute_metrics(sum_r, sum_f)

        # z-norm 组合
        zr = np.zeros(len(real_paths))
        zf = np.zeros(len(fake_paths))
        for k in layers:
            r = per_layer_real_knn[k]
            f = per_layer_fake_knn[k]
            mu, std = r.mean(), r.std() + 1e-8
            zr += (r - mu) / std
            zf += (f - mu) / std
        result["knn_znorm"] = compute_metrics(zr, zf)

        # --- Patch k-NN (如果启用) ---
        if not args.no_patch:
            real_loader2 = DataLoader(EvalDataset(real_paths), batch_size=cfg.EVAL_BATCH,
                                      num_workers=4, pin_memory=True)
            fake_loader2 = DataLoader(EvalDataset(fake_paths), batch_size=cfg.EVAL_BATCH,
                                      num_workers=4, pin_memory=True)
            real_patch = extract_patch_features(backbone, real_loader2, device, layers)
            fake_patch = extract_patch_features(backbone, fake_loader2, device, layers)

            for k in layers:
                ps_real = patch_knn_scores(calib_patch[k], real_patch[k], args.k)
                ps_fake = patch_knn_scores(calib_patch[k], fake_patch[k], args.k)
                for agg in ["mean", "q90", "max", "std"]:
                    m = compute_metrics(ps_real[agg], ps_fake[agg])
                    result[f"pknn_L{k}_{agg}"] = m

        # --- 打印 ---
        print(f"\n  {'='*70}")
        print(f"  [{name}] real={len(real_paths)}, fake={len(fake_paths)}")
        print(f"  {'='*70}")

        print(f"  Global k-NN (k={args.k}):")
        for k in layers:
            m = result[f"knn_L{k}"]
            print(f"    Layer {k:2d}       AUROC={m['auroc']:.4f}")
        m = result["knn_sum"]
        print(f"    Multi-SUM     AUROC={m['auroc']:.4f}")
        m = result["knn_znorm"]
        print(f"    Multi-ZNORM   AUROC={m['auroc']:.4f}")

        if not args.no_patch:
            print(f"  Patch k-NN (k={args.k}):")
            for k in layers:
                parts = []
                for agg in ["mean", "q90"]:
                    key = f"pknn_L{k}_{agg}"
                    if key in result:
                        parts.append(f"{agg}={result[key]['auroc']:.4f}")
                print(f"    Layer {k:2d}       {', '.join(parts)}")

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
    print(f"  MLFD k-NN 汇总 (k={args.k}, layers={layers})")
    print(f"{'='*80}")

    # Global k-NN 汇总
    header = f"  {'数据集':<25s}"
    for k in layers:
        header += f"  {'kL'+str(k):>6s}"
    header += f"  {'kSUM':>6s}  {'kZNRM':>6s}"
    if not args.no_patch:
        for k in layers:
            header += f"  {'pL'+str(k):>6s}"
    print(header)
    print(f"  {'-'*80}")

    for name, res in all_results.items():
        short = name.replace("imagenet_", "") if name.startswith("imagenet_") else name
        line = f"  {short:<25s}"
        for k in layers:
            line += f"  {res[f'knn_L{k}']['auroc']:>6.4f}"
        line += f"  {res['knn_sum']['auroc']:>6.4f}"
        line += f"  {res['knn_znorm']['auroc']:>6.4f}"
        if not args.no_patch:
            for k in layers:
                key = f"pknn_L{k}_mean"
                if key in res:
                    line += f"  {res[key]['auroc']:>6.4f}"
        print(line)

    # 保存
    save_path = os.path.join(cfg.EXP_DIR, "mlfd_knn_results.json")
    serializable = {}
    for name, res in all_results.items():
        entry = {}
        for key, val in res.items():
            if isinstance(val, dict) and "auroc" in val:
                entry[key] = {kk: float(vv) for kk, vv in val.items()}
            else:
                entry[key] = val
        serializable[name] = entry
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  结果已保存: {save_path}")


if __name__ == "__main__":
    main()
