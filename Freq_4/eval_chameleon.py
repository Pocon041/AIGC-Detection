"""
Chameleon 跨域验证 + Patch 级 Decoder 残差分析
重点: 验证 patch 级 decoder 残差统计量是否比全局 mean 更有判别力
"""

import os
import json
import warnings
from collections import Counter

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

import config as cfg
from dataset import EvalDataset, collect_chameleon_paths
from model import FreqProbe

# ==================== 信号定义 ====================

# patch 级 decoder 残差 (核心验证目标)
PATCH_DEC_KEYS = [
    "dec_cos", "dec_l2",
    "dec_pcos_mean", "dec_pcos_std", "dec_pcos_max", "dec_pcos_q90",
    "dec_pl2_mean", "dec_pl2_std", "dec_pl2_max",
    "dec_spatial_corr",
]

# 对照组: 退化类信号
DEGRADE_KEYS = [
    "freq_1_cos", "jpeg_cos", "blur_cos", "resize_cos", "C",
] + [f"noise_{s}_cos" for s in cfg.NOISE_STDS]

ALL_KEYS = PATCH_DEC_KEYS + DEGRADE_KEYS

# 模型输出的全部 key (用于提取)
FREQ_KEYS = ["freq_0_cos", "freq_0_l2", "freq_1_cos", "freq_1_l2",
             "freq_2_cos", "freq_2_l2"]
DEG3_KEYS = ["jpeg_cos", "jpeg_l2", "blur_cos", "blur_l2",
             "resize_cos", "resize_l2"]
NOISE_KEYS = []
for _std in cfg.NOISE_STDS:
    NOISE_KEYS.extend([f"noise_{_std}_cos", f"noise_{_std}_l2"])
MODEL_ALL_KEYS = (FREQ_KEYS + DEG3_KEYS + NOISE_KEYS +
                  ["dec_cos", "dec_l2"] + PATCH_DEC_KEYS +
                  ["C"])
# 去重
MODEL_ALL_KEYS = list(dict.fromkeys(MODEL_ALL_KEYS))


# ==================== 工具 ====================

def _metrics(labels, real_score, fake_score):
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


@torch.no_grad()
def extract_signals(model, loader, device, desc=""):
    accum = {k: [] for k in MODEL_ALL_KEYS}
    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        out = model.compute_degradation_profile(imgs, n_masks=cfg.N_STABILITY_MASKS)
        for k in MODEL_ALL_KEYS:
            accum[k].append(out[k].cpu().numpy())
    return {k: np.concatenate(v) for k, v in accum.items()}


def make_loader(paths):
    ds = EvalDataset(paths)
    return DataLoader(ds, batch_size=cfg.EVAL_BATCH, shuffle=False,
                      num_workers=cfg.NUM_WORKERS, pin_memory=True,
                      persistent_workers=True, prefetch_factor=4)


# ==================== 主函数 ====================

def main():
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir  = os.path.join(cfg.EXP_DIR, "eval_chameleon")
    ckpt_path = cfg.CKPT_PATH
    os.makedirs(eval_dir, exist_ok=True)

    # ---- 数据 ----
    cham_real, cham_fake = collect_chameleon_paths()
    if not cham_real or not cham_fake:
        print("Chameleon 数据集未找到，退出")
        return

    print("=" * 80)
    print("Chameleon 跨域验证 | Patch 级 Decoder 残差分析")
    print(f"  real: {len(cham_real)} 张  fake: {len(cham_fake)} 张")
    print("-" * 80)

    real_exts = Counter(os.path.splitext(p)[1].lower() for p in cham_real)
    fake_exts = Counter(os.path.splitext(p)[1].lower() for p in cham_fake)
    print(f"  real 格式: {dict(real_exts)}")
    print(f"  fake 格式: {dict(fake_exts)}")
    same_fmt = (set(real_exts.keys()) == set(fake_exts.keys()))
    print(f"  格式一致: {'是' if same_fmt else '否 (存在 confound!)'}")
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

    # ---- 提取信号 (新缓存，包含 patch 级信号) ----
    cache_real = os.path.join(eval_dir, f"cham_real_v2_ep{ckpt['epoch']}.npz")
    cache_fake = os.path.join(eval_dir, f"cham_fake_v2_ep{ckpt['epoch']}.npz")

    if os.path.exists(cache_real) and os.path.exists(cache_fake):
        real_data = {k: np.load(cache_real)[k] for k in MODEL_ALL_KEYS}
        fake_data = {k: np.load(cache_fake)[k] for k in MODEL_ALL_KEYS}
        print(f"\n[缓存] real={len(real_data['C'])} fake={len(fake_data['C'])}")
    else:
        print("\n[提取] Chameleon 信号 (含 patch 级 decoder 残差)...")
        real_loader = make_loader(cham_real)
        fake_loader = make_loader(cham_fake)
        real_data = extract_signals(model, real_loader, device, desc="Chameleon real")
        fake_data = extract_signals(model, fake_loader, device, desc="Chameleon fake")
        np.savez(cache_real, **real_data)
        np.savez(cache_fake, **fake_data)
        print(f"  已缓存")

    labels = np.array([0] * len(real_data["C"]) + [1] * len(fake_data["C"]))

    # ---- 评估 ----
    result = {}
    for k in ALL_KEYS:
        auroc, aupr, acc = _metrics(labels, real_data[k], fake_data[k])
        result[k] = {"auroc": round(auroc, 4), "aupr": round(aupr, 4),
                     "acc": round(acc, 4)}

    # ---- Patch 级 Decoder 残差 (核心) ----
    print(f"\n{'='*70}")
    print(f"  Patch 级 Decoder 残差分析 (核心)")
    print(f"{'='*70}")
    print(f"  {'信号':<20} {'AUROC':>8} {'AUPR':>8} {'ACC':>8}  {'real_mean':>10} {'fake_mean':>10}")
    print(f"  {'-'*68}")

    for k in PATCH_DEC_KEYS:
        r = result[k]
        rm = real_data[k].mean()
        fm = fake_data[k].mean()
        tag = ""
        if r["auroc"] >= 0.70:
            tag = " ***"
        elif r["auroc"] >= 0.60:
            tag = " **"
        print(f"  {k:<20} {r['auroc']:>8.4f} {r['aupr']:>8.4f} {r['acc']:>8.4f}"
              f"  {rm:>10.6f} {fm:>10.6f}{tag}")

    # ---- 退化类对照组 ----
    print(f"\n  退化类信号 (对照组, 预期: 弱)")
    print(f"  {'-'*68}")
    for k in DEGRADE_KEYS:
        r = result[k]
        rm = real_data[k].mean()
        fm = fake_data[k].mean()
        print(f"  {k:<20} {r['auroc']:>8.4f} {r['aupr']:>8.4f} {r['acc']:>8.4f}"
              f"  {rm:>10.6f} {fm:>10.6f}")

    # ---- z-score 归一化加权组合 ----
    print(f"\n{'='*70}")
    print(f"  组合信号测试")
    print(f"{'='*70}")

    # 用 real (校准集) 的 mean/std 做 z-score
    def z_score(data, key):
        mu = real_data[key].mean()
        std = real_data[key].std().clip(min=1e-8)
        return (data[key] - mu) / std

    combos = {
        "dec_cos only":         ["dec_cos"],
        "dec_pcos_mean only":   ["dec_pcos_mean"],
        "pcos_mean+std":        ["dec_pcos_mean", "dec_pcos_std"],
        "pcos_mean+std+max":    ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max"],
        "pcos_mean+std+q90":    ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_q90"],
        "pcos_all":             ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max", "dec_pcos_q90"],
        "pcos_all+spatial":     ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max",
                                 "dec_pcos_q90", "dec_spatial_corr"],
        "all_dec":              PATCH_DEC_KEYS,
    }

    print(f"  {'组合':<25} {'AUROC':>8} {'AUPR':>8} {'ACC':>8}")
    print(f"  {'-'*55}")

    for name, keys in combos.items():
        real_sum = sum(z_score(real_data, k) for k in keys)
        fake_sum = sum(z_score(fake_data, k) for k in keys)
        a, p, ac = _metrics(labels, real_sum, fake_sum)
        tag = " ***" if a >= 0.70 else (" **" if a >= 0.65 else "")
        print(f"  {name:<25} {a:>8.4f} {p:>8.4f} {ac:>8.4f}{tag}")

    print(f"{'='*70}")

    # ---- 保存 ----
    out_path = os.path.join(eval_dir, "results_chameleon_v2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
