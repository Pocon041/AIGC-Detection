"""
FreqProbe 推理评估脚本

四个检测信号
-----------
A  : Feature-Level Frequency MSE  —— Decoder 在 masked patch 处的特征预测误差
B  : Frequency Perturbation Response Profile  —— 去掉各频段后 Backbone 特征漂移（3 维）
C  : Multi-Mask Feature Stability  —— 多次频率 mask 下 Backbone 全局特征方差
D  : Cross-Scale Statistical Consistency  —— 相邻频段 patch 能量的 Pearson 相关（2 维）

融合
----
将 (A, B0, B1, B2, C, D0, D1) 共 7 维拼接，用 GMM 对 real-only 校准集建模，
负对数似然作为 COMB 综合异常分数。

各信号也独立报告 AUROC / AUPR / ACC。
"""

import os
import json
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"]       = "4"
os.environ["OPENBLAS_NUM_THREADS"]  = "4"
os.environ["MKL_NUM_THREADS"]       = "4"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture

import config as cfg
from dataset import EvalDataset, collect_calib_paths, collect_val_paths
from model import FreqProbe


# ==================== 信号计算 ====================

# 信号规格: (名称, 维度)
SIGNAL_KEYS = ["A", "B_d", "B_s", "B_p", "X", "C", "D"]
SIGNAL_DIMS = {"A": 1, "B_d": 3, "B_s": 3, "B_p": 6, "X": 3, "C": 1, "D": 2}


@torch.no_grad()
def compute_all_signals(model: FreqProbe, loader: DataLoader,
                        device: torch.device,
                        desc: str = "") -> dict:
    """
    对 loader 中的所有图像计算信号。
    返回 dict: {key: ndarray} 按 SIGNAL_KEYS 排列。
    """
    accum = {k: [] for k in SIGNAL_KEYS}

    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        sigs = model.compute_all_signals_batched(imgs, n_masks=cfg.N_STABILITY_MASKS)
        for k in SIGNAL_KEYS:
            accum[k].append(sigs[k].cpu().numpy())

    return {k: np.concatenate(v) for k, v in accum.items()}


def signals_to_feature_vec(signals: dict) -> np.ndarray:
    """
    将所有信号拼接为特征向量:
    [A(1), B_d(3), B_s(3), B_p(6), C(1), D(2)] = 16 维
    """
    parts = []
    for k in SIGNAL_KEYS:
        arr = signals[k]
        if arr.ndim == 1:
            parts.append(arr.reshape(-1, 1))
        else:
            parts.append(arr)
    return np.hstack(parts)


# ==================== DataLoader 工厂 ====================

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
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = os.path.join(cfg.EXP_DIR, "eval")
    ckpt_path = os.path.join(cfg.EXP_DIR, "best.pt")
    os.makedirs(eval_dir, exist_ok=True)

    print("=" * 80)
    print("FreqProbe 评估（多尺度频率扰动 + Backbone 特征探测）")
    print("-" * 80)
    print("A   : Feature-Level Frequency MSE（特征预测误差, 1维）")
    print("B_d : Deep Perturbation Response（深层全局余弦, 3维）")
    print("B_s : Shallow Perturbation Response（浅层全局余弦, 3维）")
    print("B_p : Patch-Level Perturbation Stats（Patch级max/std, 6维）")
    print("X   : Cross-Layer Perturbation Consistency（跨层扰动一致性, 3维）")
    print("C   : Multi-Mask Feature Stability（多mask特征方差, 1维）")
    print("D   : Cross-Scale Consistency（跨尺度一致性, 2维）")
    print("COMB: GMM 联合密度估计（19维融合）")
    print("=" * 80)

    # ---- 加载模型 ----
    print(f"\n加载 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    dec_state = ckpt["decoder"]
    if any(k.startswith("_orig_mod.") for k in dec_state):
        dec_state = {k.replace("_orig_mod.", "", 1): v for k, v in dec_state.items()}

    model = FreqProbe().to(device)
    model.decoder.load_state_dict(dec_state)
    model.eval()
    print(f"  epoch={ckpt['epoch']}  loss={ckpt['loss']:.5f}  "
          f"backbone={ckpt.get('backbone', cfg.BACKBONE_NAME)}  "
          f"target_band={ckpt.get('target_band', cfg.TARGET_BAND)}")

    # ---- 校准集 ----
    epoch_tag   = ckpt["epoch"]
    cache_path  = os.path.join(eval_dir, f"calib_signals_ep{epoch_tag}.npz")

    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        calib_signals = {k: cached[k] for k in SIGNAL_KEYS}
        print(f"\n[校准] 加载缓存: {len(calib_signals['A'])} 张")
    else:
        print("\n[校准] 计算校准集信号...")
        calib_paths  = collect_calib_paths()
        calib_loader = make_loader(calib_paths)
        calib_signals = compute_all_signals(model, calib_loader, device,
                                            desc="校准集")
        np.savez(cache_path, **calib_signals)

    calib_feat = signals_to_feature_vec(calib_signals)   # (N_calib, 19)
    n_calib = len(calib_feat)

    # 校准分布统计（用于各信号独立 z-score）
    calib_stats = {}
    for key in SIGNAL_KEYS:
        arr = calib_signals[key]
        ndim = SIGNAL_DIMS[key]
        if ndim == 1:
            calib_stats[key] = (float(arr.mean()), max(float(arr.std()), 1e-8))
        else:
            for j in range(ndim):
                col = arr[:, j]
                calib_stats[f"{key}{j}"] = (float(col.mean()), max(float(col.std()), 1e-8))

    print(f"  校准集: {n_calib} 张, 特征维度: {calib_feat.shape[1]}")
    for key in SIGNAL_KEYS:
        if SIGNAL_DIMS[key] == 1:
            print(f"  {key:<4}: mean={calib_stats[key][0]:.6f}  std={calib_stats[key][1]:.6f}")

    # GMM 拟合
    gmm = GaussianMixture(
        n_components=cfg.GMM_K,
        covariance_type="full",
        random_state=42,
        max_iter=300,
    )
    gmm.fit(calib_feat)
    comb_calib = -gmm.score_samples(calib_feat)
    comb_thr   = float(np.percentile(comb_calib, 100 * (1 - cfg.CONFORMAL_ALPHA)))
    print(f"  COMB: GMM K={cfg.GMM_K}, 95th pct 阈值={comb_thr:.3f}")

    # z-score 转换函数
    def to_z(arr, key):
        mu, std = calib_stats[key]
        return np.abs((arr - mu) / std)

    z_thr = 1.96   # 双侧 95%

    # ---- 逐生成器评估 ----
    results = {}
    valid_gens = [g for g in cfg.GENIMAGE_GENERATORS
                  if any(collect_val_paths(g))]

    gen_bar = tqdm(valid_gens, desc="评估生成器", ncols=100, unit="gen")

    for gen in gen_bar:
        gen_bar.set_description(f"评估 [{gen}]")
        real_paths, fake_paths = collect_val_paths(gen)
        if not real_paths or not fake_paths:
            tqdm.write(f"  跳过 {gen}: 路径为空")
            continue

        real_loader = make_loader(real_paths)
        fake_loader = make_loader(fake_paths)

        real_sig = compute_all_signals(model, real_loader, device, desc="  real")
        fake_sig = compute_all_signals(model, fake_loader, device, desc="  fake")

        labels = np.array([0] * len(real_sig["A"]) + [1] * len(fake_sig["A"]))

        def _metrics(real_score, fake_score, thr):
            all_score = np.concatenate([real_score, fake_score])
            auroc = float(roc_auc_score(labels, all_score))
            aupr  = float(average_precision_score(labels, all_score))
            tp_r  = int((real_score <  thr).sum())
            tp_f  = int((fake_score >= thr).sum())
            acc   = (tp_r + tp_f) / len(labels)
            return auroc, aupr, acc

        gen_result = {}
        all_sigs = SIGNAL_KEYS + ["COMB"]

        # 各信号独立评估
        for key in SIGNAL_KEYS:
            ndim = SIGNAL_DIMS[key]
            if ndim == 1:
                r_score = to_z(real_sig[key], key)
                f_score = to_z(fake_sig[key], key)
            else:
                r_score = np.mean(
                    [to_z(real_sig[key][:, j], f"{key}{j}") for j in range(ndim)],
                    axis=0)
                f_score = np.mean(
                    [to_z(fake_sig[key][:, j], f"{key}{j}") for j in range(ndim)],
                    axis=0)
            auroc, aupr, acc = _metrics(r_score, f_score, z_thr)
            gen_result[key] = {"auroc": round(auroc, 4), "aupr": round(aupr, 4),
                               "acc": round(acc, 4)}

        # COMB: GMM 16 维融合
        real_feat = signals_to_feature_vec(real_sig)
        fake_feat = signals_to_feature_vec(fake_sig)
        real_comb = -gmm.score_samples(real_feat)
        fake_comb = -gmm.score_samples(fake_feat)
        auroc_comb, aupr_comb, acc_comb = _metrics(real_comb, fake_comb, comb_thr)
        gen_result["COMB"] = {"auroc": round(auroc_comb, 4),
                              "aupr": round(aupr_comb, 4),
                              "acc": round(acc_comb, 4)}

        results[gen] = gen_result

        # 输出格式: AUROC/AUPR
        parts = [f"  {gen[:24]:<24}"]
        for key in all_sigs:
            a = gen_result[key]["auroc"]
            p = gen_result[key]["aupr"]
            parts.append(f"{key}={a:.3f}/{p:.3f}")
        tqdm.write("  ".join(parts))

    # ---- 汇总 ----
    all_sigs = SIGNAL_KEYS + ["COMB"]
    if results:
        print("\n" + "=" * 80)
        print("平均结果 (AUROC / AUPR / ACC)")
        print("-" * 80)
        for sig in all_sigs:
            vals  = [v[sig]["auroc"] for v in results.values()]
            auprs = [v[sig]["aupr"]  for v in results.values()]
            accs  = [v[sig]["acc"]   for v in results.values()]
            print(f"  {sig:<5} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")
        print("=" * 80)

        summary = {}
        for sig in all_sigs:
            summary[sig] = {
                "auroc": round(float(np.mean([v[sig]["auroc"] for v in results.values()])), 4),
                "aupr":  round(float(np.mean([v[sig]["aupr"]  for v in results.values()])), 4),
                "acc":   round(float(np.mean([v[sig]["acc"]   for v in results.values()])), 4),
            }
        results["_mean"] = summary

    out_path = os.path.join(eval_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    evaluate()
