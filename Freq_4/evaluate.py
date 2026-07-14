"""
FreqProbe-MDDT v3 评估脚本
Patch 级 Decoder 残差分析 + 多域退化对照

信号体系 (31 维):
  频段扰动 (6D): freq_0/1/2_cos/l2
  JPEG/blur/resize (6D): jpeg/blur/resize_cos/l2
  多尺度噪声 (8D): noise_{0.01/0.02/0.05/0.10}_cos/l2
  全局 decoder (2D): dec_cos/l2
  patch 级 decoder (8D): dec_pcos_mean/std/max/q90, dec_pl2_mean/std/max, dec_spatial_corr
  标量 (1D): C

融合策略:
  COMB_ALL    : 全信号 GMM
  COMB_TOP    : top 信号 GMM
  WSUM_TOP    : top 信号 z-score 求和
  WSUM_DEC    : patch 级 decoder 信号 z-score 求和
  WSUM_NOISE  : 噪声 cos z-score 求和

用法:
    python evaluate.py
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
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.mixture import GaussianMixture

import config as cfg
from dataset import EvalDataset, collect_calib_paths, collect_val_paths
from model import FreqProbe

# ==================== 信号定义 ====================

# 频段扰动
FREQ_KEYS = ["freq_0_cos", "freq_0_l2", "freq_1_cos", "freq_1_l2",
             "freq_2_cos", "freq_2_l2"]
# JPEG / blur / resize
DEG3_KEYS = ["jpeg_cos", "jpeg_l2", "blur_cos", "blur_l2",
             "resize_cos", "resize_l2"]
# 多尺度噪声
NOISE_KEYS = []
for _std in cfg.NOISE_STDS:
    NOISE_KEYS.extend([f"noise_{_std}_cos", f"noise_{_std}_l2"])
# 全局 decoder
DEC_GLOBAL_KEYS = ["dec_cos", "dec_l2"]
# patch 级 decoder 残差
DEC_PATCH_KEYS = ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max", "dec_pcos_q90",
                  "dec_pl2_mean", "dec_pl2_std", "dec_pl2_max",
                  "dec_spatial_corr"]
# 标量
SCALAR_KEYS = ["C"]

ALL_KEYS = (FREQ_KEYS + DEG3_KEYS + NOISE_KEYS +
            DEC_GLOBAL_KEYS + DEC_PATCH_KEYS + SCALAR_KEYS)  # 31 维


# ==================== 工具函数 ====================

def _metrics(labels, real_score, fake_score):
    """AUROC / AUPR / ACC (Youden's J)"""
    all_score = np.concatenate([real_score, fake_score])
    auroc = float(roc_auc_score(labels, all_score))
    aupr  = float(average_precision_score(labels, all_score))
    fpr, tpr, thresholds = roc_curve(labels, all_score)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thr = thresholds[best_idx]
    preds = (all_score >= best_thr).astype(int)
    acc = float((preds == labels).mean())
    return auroc, aupr, acc


def _to_matrix(data: dict, keys: list) -> np.ndarray:
    """将 dict 中指定 key 拼成 (N, len(keys)) 矩阵"""
    return np.column_stack([data[k] for k in keys])


class SignalNormalizer:
    """用校准集的 mean/std 对信号做 z-score 归一化"""

    def __init__(self):
        self.mean = {}
        self.std  = {}

    def fit(self, calib_data: dict, keys: list):
        for k in keys:
            self.mean[k] = calib_data[k].mean()
            self.std[k]  = calib_data[k].std().clip(min=1e-8)

    def transform(self, data: dict, keys: list) -> dict:
        return {k: (data[k] - self.mean[k]) / self.std[k] for k in keys}


def _weighted_sum(data: dict, keys: list) -> np.ndarray:
    """等权归一化求和"""
    return np.sum([data[k] for k in keys], axis=0)


# ==================== 数据提取 ====================

@torch.no_grad()
def extract_signals(model: FreqProbe, loader: DataLoader,
                    device: torch.device, desc: str = "") -> dict:
    """提取全部 31 维信号 (含 patch 级 decoder 残差)"""
    accum = {k: [] for k in ALL_KEYS}

    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        out = model.compute_degradation_profile(imgs, n_masks=cfg.N_STABILITY_MASKS)
        for k in ALL_KEYS:
            accum[k].append(out[k].cpu().numpy())

    return {k: np.concatenate(v) for k, v in accum.items()}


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


# ==================== 主评估 ====================

def evaluate():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir  = os.path.join(cfg.EXP_DIR, "eval_mddt_v2")
    ckpt_path = cfg.CKPT_PATH
    os.makedirs(eval_dir, exist_ok=True)

    noise_strs = "/".join([str(s) for s in cfg.NOISE_STDS])
    print("=" * 80)
    print("FreqProbe-MDDT v3: Patch 级 Decoder 残差 + 多域退化对照")
    print("-" * 80)
    print(f"信号维度: freq(6) + deg3(6) + noise({len(NOISE_KEYS)}) "
          f"+ dec_global(2) + dec_patch(8) + C(1) = {len(ALL_KEYS)}D")
    print(f"TOP 信号: {cfg.TOP_SIGNALS}")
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
    print(f"  epoch={ckpt['epoch']}  loss={ckpt['loss']:.5f}")

    # ---- 校准集 ----
    epoch_tag  = ckpt["epoch"]
    cache_path = os.path.join(eval_dir, f"calib_mddt_v3_ep{epoch_tag}.npz")

    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        calib_data = {k: cached[k] for k in ALL_KEYS}
        print(f"\n[校准] 加载缓存: {len(calib_data['C'])} 张")
    else:
        print("\n[校准] 提取校准集退化响应...")
        calib_paths  = collect_calib_paths()
        calib_loader = make_loader(calib_paths)
        calib_data   = extract_signals(model, calib_loader, device, desc="校准集")
        np.savez(cache_path, **calib_data)
        print(f"  已缓存: {cache_path}")

    print(f"  校准集: {len(calib_data['C'])} 张")

    # ---- 校准集统计 ----
    print("\n[校准集统计]")
    for k in ALL_KEYS:
        v = calib_data[k]
        print(f"  {k:>18}: mean={v.mean():.6f}  std={v.std():.6f}")

    # ---- 信号归一化器 (用于加权求和) ----
    normalizer = SignalNormalizer()
    normalizer.fit(calib_data, ALL_KEYS)

    # ---- GMM 拟合 ----
    # 1) 全信号 GMM
    calib_all = _to_matrix(calib_data, ALL_KEYS)
    gmm_all = GaussianMixture(n_components=cfg.GMM_K, covariance_type="full",
                               random_state=42, max_iter=300)
    gmm_all.fit(calib_all)

    # 2) Top 信号 GMM
    top_keys = [k for k in cfg.TOP_SIGNALS if k in ALL_KEYS]
    calib_top = _to_matrix(calib_data, top_keys)
    gmm_top = GaussianMixture(n_components=cfg.GMM_K, covariance_type="full",
                               random_state=42, max_iter=300)
    gmm_top.fit(calib_top)

    # 3) 仅噪声 GMM
    noise_cos_keys = [f"noise_{s}_cos" for s in cfg.NOISE_STDS]
    calib_nc = _to_matrix(calib_data, noise_cos_keys)
    gmm_nc = GaussianMixture(n_components=cfg.GMM_K, covariance_type="full",
                              random_state=42, max_iter=300)
    gmm_nc.fit(calib_nc)

    # 4) Patch 级 decoder 信号 (Chameleon 验证最强方向)
    dec_top_keys = ["dec_pcos_mean", "dec_pcos_q90", "dec_pl2_mean"]

    print(f"\n  COMB_ALL:    GMM on {calib_all.shape[1]}D (全部信号)")
    print(f"  COMB_TOP:    GMM on {calib_top.shape[1]}D ({', '.join(top_keys)})")
    print(f"  COMB_NOISE:  GMM on {calib_nc.shape[1]}D (仅噪声 cos)")
    print(f"  WSUM_DEC:    z-score sum of {', '.join(dec_top_keys)}")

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

        real_data = extract_signals(model, real_loader, device, desc="  real")
        fake_data = extract_signals(model, fake_loader, device, desc="  fake")

        labels = np.array([0] * len(real_data["C"]) + [1] * len(fake_data["C"]))

        gen_result = {}

        # ---- 各信号独立评估 ----
        for k in ALL_KEYS:
            auroc, aupr, acc = _metrics(labels, real_data[k], fake_data[k])
            gen_result[k] = {"auroc": round(auroc, 4), "aupr": round(aupr, 4),
                             "acc": round(acc, 4)}

        # ---- GMM 融合 ----
        # COMB_ALL
        real_all = _to_matrix(real_data, ALL_KEYS)
        fake_all = _to_matrix(fake_data, ALL_KEYS)
        rc = -gmm_all.score_samples(real_all)
        fc = -gmm_all.score_samples(fake_all)
        a, p, ac = _metrics(labels, rc, fc)
        gen_result["COMB_ALL"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                   "acc": round(ac, 4)}

        # COMB_TOP
        real_t = _to_matrix(real_data, top_keys)
        fake_t = _to_matrix(fake_data, top_keys)
        rc = -gmm_top.score_samples(real_t)
        fc = -gmm_top.score_samples(fake_t)
        a, p, ac = _metrics(labels, rc, fc)
        gen_result["COMB_TOP"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                   "acc": round(ac, 4)}

        # COMB_NOISE
        real_nc = _to_matrix(real_data, noise_cos_keys)
        fake_nc = _to_matrix(fake_data, noise_cos_keys)
        rc = -gmm_nc.score_samples(real_nc)
        fc = -gmm_nc.score_samples(fake_nc)
        a, p, ac = _metrics(labels, rc, fc)
        gen_result["COMB_NOISE"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                     "acc": round(ac, 4)}

        # ---- 加权求和融合 (z-score 归一化后等权) ----
        real_norm = normalizer.transform(real_data, ALL_KEYS)
        fake_norm = normalizer.transform(fake_data, ALL_KEYS)

        # WSUM_TOP: top 信号加权求和
        r_wt = _weighted_sum(real_norm, top_keys)
        f_wt = _weighted_sum(fake_norm, top_keys)
        a, p, ac = _metrics(labels, r_wt, f_wt)
        gen_result["WSUM_TOP"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                   "acc": round(ac, 4)}

        # WSUM_DEC: patch 级 decoder 信号加权求和
        r_wd = _weighted_sum(real_norm, dec_top_keys)
        f_wd = _weighted_sum(fake_norm, dec_top_keys)
        a, p, ac = _metrics(labels, r_wd, f_wd)
        gen_result["WSUM_DEC"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                   "acc": round(ac, 4)}

        # WSUM_NOISE: 仅噪声 cos 加权求和
        r_wn = _weighted_sum(real_norm, noise_cos_keys)
        f_wn = _weighted_sum(fake_norm, noise_cos_keys)
        a, p, ac = _metrics(labels, r_wn, f_wn)
        gen_result["WSUM_NOISE"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                     "acc": round(ac, 4)}

        results[gen] = gen_result

        # 简洁输出
        parts = [f"  {gen[:18]:<18}"]
        for k in ["dec_pcos_mean", "dec_cos", "WSUM_DEC", "COMB_TOP", "WSUM_TOP"]:
            a = gen_result[k]["auroc"]
            parts.append(f"{k}={a:.3f}")
        tqdm.write("  ".join(parts))

    # ---- 汇总 ----
    comb_keys = ["COMB_ALL", "COMB_TOP", "COMB_NOISE", "WSUM_TOP", "WSUM_DEC", "WSUM_NOISE"]
    all_sigs = ALL_KEYS + comb_keys

    if results:
        print("\n" + "=" * 80)
        print("平均结果 (AUROC / AUPR / ACC)")
        print("-" * 80)

        print("  [频段扰动]")
        for k in FREQ_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [JPEG / blur / resize]")
        for k in DEG3_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [多尺度噪声]")
        for k in NOISE_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [全局 decoder]")
        for k in DEC_GLOBAL_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [patch 级 decoder 残差]")
        for k in DEC_PATCH_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [标量]")
        for k in SCALAR_KEYS:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")

        print("  [融合]")
        for k in comb_keys:
            vals = [v[k]["auroc"] for v in results.values()]
            auprs = [v[k]["aupr"] for v in results.values()]
            accs = [v[k]["acc"] for v in results.values()]
            print(f"    {k:<20} AUROC={np.mean(vals):.4f}  "
                  f"AUPR={np.mean(auprs):.4f}  ACC={np.mean(accs):.4f}")
        print("=" * 80)

        # 保存
        summary = {}
        for sig in all_sigs:
            summary[sig] = {
                "auroc": round(float(np.mean([v[sig]["auroc"]
                                              for v in results.values()])), 4),
                "aupr":  round(float(np.mean([v[sig]["aupr"]
                                              for v in results.values()])), 4),
                "acc":   round(float(np.mean([v[sig]["acc"]
                                              for v in results.values()])), 4),
            }
        results["_mean"] = summary
        results["_config"] = {
            "jpeg_quality": cfg.JPEG_QUALITY,
            "blur_sigma": cfg.DEGRADE_BLUR_SIGMA,
            "resize_factor": cfg.RESIZE_FACTOR,
            "noise_stds": cfg.NOISE_STDS,
            "top_signals": cfg.TOP_SIGNALS,
        }

    out_path = os.path.join(eval_dir, "results_mddt_v3.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")
    print(f"\n提示: 运行 python eval_chameleon.py 做跨域验证")


# ==================== 入口 ====================

if __name__ == "__main__":
    evaluate()
