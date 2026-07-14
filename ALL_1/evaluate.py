"""
RDF 完整评估脚本 (Phase 2)

流程:
  1. 加载训练好的跨层预测器
  2. 校准集 (real only) -> 提取 Module A + Module B 信号 -> 拟合 GMM
  3. 在 Chameleon + GenImage 全部生成器上评估
  4. 消融: Module A only / Module B only / A+B 组合

用法:
    python evaluate.py
    python evaluate.py --ckpt experiments/best.pt
"""

import argparse
import os
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

os.environ["OMP_NUM_THREADS"] = "4"

import config as cfg
from dataset import (EvalDataset, collect_calib_paths,
                     collect_chameleon_paths, collect_val_paths)
from model import RDFModel


# ==================== Module B 精选信号 ====================
# 基于 Phase 0 跨数据集稳定的 top 信号
ORBIT_TOP_KEYS = [
    "og_mag_2_5",
    "og_cos_2_5",
    "og_mag_8_11",
    "op_cos_5_8_mean",
    "orbit_span_cos",
]


# ==================== 工具函数 ====================

def extract_all_signals(model, loader, device):
    """提取 Module A + Module B 全部信号"""
    all_signals = {}
    for x in tqdm(loader, desc="提取", ncols=80, leave=False):
        x = x.to(device, non_blocking=True)
        signals = model.compute_all_signals(x)
        for k, v in signals.items():
            if k not in all_signals:
                all_signals[k] = []
            all_signals[k].append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_signals.items()}


def signals_to_matrix(signals_dict, keys):
    return np.column_stack([signals_dict[k] for k in keys])


def compute_metrics(real_scores, fake_scores):
    """计算 AUROC, AUPR, ACC"""
    labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    scores = np.concatenate([real_scores, fake_scores])

    auc = roc_auc_score(labels, scores)
    if auc < 0.5:
        scores = -scores
        auc = 1.0 - auc
    ap = average_precision_score(labels, scores)

    thr = np.median(scores)
    acc1 = ((scores >= thr) == labels).mean()
    acc2 = ((scores < thr) == labels).mean()
    acc = max(acc1, acc2)

    return {"auroc": auc, "aupr": ap, "acc": acc}


# ==================== 主流程 ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=None,
                        help="预测器 checkpoint 路径 (默认: experiments/best.pt)")
    parser.add_argument("--max_calib", type=int, default=3000)
    parser.add_argument("--max_eval", type=int, default=500)
    parser.add_argument("--gmm_k", type=int, default=None)
    args = parser.parse_args()

    if args.gmm_k is not None:
        cfg.GMM_K = args.gmm_k

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ---- 加载模型 + checkpoint ----
    model = RDFModel().to(device)

    ckpt_path = args.ckpt or os.path.join(cfg.EXP_DIR, "best.pt")
    if os.path.exists(ckpt_path):
        print(f"加载 checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["predictors"]
        cleaned = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        model.predictors.load_state_dict(cleaned, strict=True)
        print(f"  epoch={ckpt.get('epoch','?')}, loss={ckpt.get('loss','?')}")
    else:
        print(f"未找到 checkpoint: {ckpt_path}")
        print("  将仅评估 Module B (轨道几何)")

    model.eval()

    # ---- 确定信号列表 ----
    # Module A 信号 (跨层预测残差)
    module_a_keys = []
    for src, tgt in cfg.PREDICTOR_PAIRS:
        prefix = f"cl_{src}_{tgt}"
        module_a_keys.extend([
            f"{prefix}_pcos_mean", f"{prefix}_pcos_std",
            f"{prefix}_pcos_q90",  f"{prefix}_spatial",
        ])

    # Module B 精选信号
    module_b_keys = ORBIT_TOP_KEYS

    # 组合
    all_keys = module_a_keys + module_b_keys

    print(f"\n信号体系:")
    print(f"  Module A ({len(module_a_keys)}D): {module_a_keys}")
    print(f"  Module B ({len(module_b_keys)}D): {module_b_keys}")
    print(f"  合计: {len(all_keys)}D")

    # ---- 校准集 ----
    print(f"\n[1/3] 校准集信号提取 + GMM 拟合...")
    calib_paths = collect_calib_paths()
    if len(calib_paths) > args.max_calib:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(calib_paths), args.max_calib, replace=False)
        calib_paths = [calib_paths[i] for i in idx]
    print(f"  校准集: {len(calib_paths)} 张 real")

    calib_loader = DataLoader(EvalDataset(calib_paths), batch_size=cfg.EVAL_BATCH,
                              num_workers=4, pin_memory=True)
    calib_signals = extract_all_signals(model, calib_loader, device)

    # 拟合 3 个 GMM: A only, B only, A+B
    def fit_gmm(keys, name):
        mat = signals_to_matrix(calib_signals, keys)
        gmm = GaussianMixture(n_components=cfg.GMM_K, covariance_type="full",
                              random_state=42, max_iter=200)
        gmm.fit(mat)
        nll = -gmm.score_samples(mat)
        print(f"  {name} ({len(keys)}D): NLL mean={nll.mean():.2f}, std={nll.std():.2f}")
        return gmm

    gmm_a  = fit_gmm(module_a_keys, "Module A")
    gmm_b  = fit_gmm(module_b_keys, "Module B")
    gmm_ab = fit_gmm(all_keys,      "A+B 组合")

    # ---- 评估 ----
    print(f"\n[2/3] 评估...")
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

        real_sig = extract_all_signals(model, real_loader, device)
        fake_sig = extract_all_signals(model, fake_loader, device)

        result = {"n_real": len(real_paths), "n_fake": len(fake_paths)}

        # 单信号 AUROC
        single = {}
        for k in all_keys:
            m = compute_metrics(real_sig[k], fake_sig[k])
            single[k] = m["auroc"]
        result["single"] = single

        # GMM 组合
        for gname, gmm, keys in [("A", gmm_a, module_a_keys),
                                   ("B", gmm_b, module_b_keys),
                                   ("AB", gmm_ab, all_keys)]:
            real_nll = -gmm.score_samples(signals_to_matrix(real_sig, keys))
            fake_nll = -gmm.score_samples(signals_to_matrix(fake_sig, keys))
            m = compute_metrics(real_nll, fake_nll)
            result[f"gmm_{gname}"] = m

        # 输出
        short = name
        print(f"\n  {'='*65}")
        print(f"  [{short}] real={len(real_paths)}, fake={len(fake_paths)}")
        print(f"  {'='*65}")
        for gname in ["A", "B", "AB"]:
            m = result[f"gmm_{gname}"]
            dim = {"A": len(module_a_keys), "B": len(module_b_keys),
                   "AB": len(all_keys)}[gname]
            print(f"  GMM-{gname} ({dim}D)  "
                  f"AUROC={m['auroc']:.4f}  AUPR={m['aupr']:.4f}  ACC={m['acc']:.4f}")

        # Module A 单信号 top 5
        a_top = sorted([(k, single[k]) for k in module_a_keys],
                       key=lambda x: x[1], reverse=True)[:5]
        print(f"  Module A top 5:")
        for k, auc in a_top:
            print(f"    {k:30s}  AUROC={auc:.4f}")

        # Module B 单信号
        print(f"  Module B 精选:")
        for k in module_b_keys:
            print(f"    {k:30s}  AUROC={single[k]:.4f}")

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
    print(f"\n{'='*75}")
    print(f"  RDF 评估汇总")
    print(f"{'='*75}")
    header = (f"  {'数据集':<30s}  "
              f"{'GMM-A':>7s}  {'GMM-B':>7s}  {'GMM-AB':>7s}  {'BestSingle':>10s}")
    print(header)
    print(f"  {'-'*75}")

    gmm_a_list, gmm_b_list, gmm_ab_list, best_list = [], [], [], []
    for name, res in all_results.items():
        short = name.replace("imagenet_", "") if name.startswith("imagenet_") else name
        ga = res["gmm_A"]["auroc"]
        gb = res["gmm_B"]["auroc"]
        gab = res["gmm_AB"]["auroc"]
        bs = max(res["single"].values())
        gmm_a_list.append(ga)
        gmm_b_list.append(gb)
        gmm_ab_list.append(gab)
        best_list.append(bs)
        print(f"  {short:<30s}  {ga:>7.4f}  {gb:>7.4f}  {gab:>7.4f}  {bs:>10.4f}")

    if gmm_a_list:
        print(f"  {'-'*75}")
        print(f"  {'平均':<30s}  {np.mean(gmm_a_list):>7.4f}  "
              f"{np.mean(gmm_b_list):>7.4f}  {np.mean(gmm_ab_list):>7.4f}  "
              f"{np.mean(best_list):>10.4f}")

    # 保存
    save_path = os.path.join(cfg.EXP_DIR, "evaluate_results.json")
    serializable = {}
    for name, res in all_results.items():
        entry = {
            "gmm_A":  {k: float(v) for k, v in res["gmm_A"].items()},
            "gmm_B":  {k: float(v) for k, v in res["gmm_B"].items()},
            "gmm_AB": {k: float(v) for k, v in res["gmm_AB"].items()},
            "n_real":  res["n_real"],
            "n_fake":  res["n_fake"],
        }
        serializable[name] = entry
    with open(save_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\n  结果已保存: {save_path}")


if __name__ == "__main__":
    main()
