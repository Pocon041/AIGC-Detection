"""
DDA-COCO 跨域验证脚本
real = COCO val2017 (JPEG), fake = 6 个扩散模型生成

目的:
  1. 验证 patch 级 decoder 残差是否在另一个跨域基准上有效
  2. 与 Chameleon 结果对比，确认信号的普适性
  3. 注意: COCO val2017 是 JPEG 压缩图，与 GenImage real 类似

路径:
  real: ~/COCO/val2017/
  fake: ~/DDA-COCO/{generator}/ (每个 generator 下直接是图片或有 val2017 子目录)
"""

import os
import json
import warnings
from pathlib import Path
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
from dataset import EvalDataset
from model import FreqProbe

# ==================== 路径配置 ====================

_HOME = os.path.expanduser("~")
COCO_VAL = os.path.join(_HOME, "COCO", "val2017")
DDA_ROOT = os.path.join(_HOME, "DDA-COCO")

DDA_GENERATORS = [
    "FLUX.1",
    "sd-vae-ft-ema",
    "sd-vae-ft-mse",
    "sdxl-vae",
    "stable-diffusion-2-1",
    "stable-diffusion-3.5-large",
]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# ==================== 信号定义 ====================

PATCH_DEC_KEYS = [
    "dec_cos", "dec_l2",
    "dec_pcos_mean", "dec_pcos_std", "dec_pcos_max", "dec_pcos_q90",
    "dec_pl2_mean", "dec_pl2_std", "dec_pl2_max",
    "dec_spatial_corr",
]

DEGRADE_KEYS = [
    "freq_1_cos", "jpeg_cos", "blur_cos", "resize_cos", "C",
] + [f"noise_{s}_cos" for s in cfg.NOISE_STDS]

EVAL_KEYS = PATCH_DEC_KEYS + DEGRADE_KEYS

# 模型输出全量 key
FREQ_KEYS = ["freq_0_cos", "freq_0_l2", "freq_1_cos", "freq_1_l2",
             "freq_2_cos", "freq_2_l2"]
DEG3_KEYS = ["jpeg_cos", "jpeg_l2", "blur_cos", "blur_l2",
             "resize_cos", "resize_l2"]
NOISE_KEYS = []
for _std in cfg.NOISE_STDS:
    NOISE_KEYS.extend([f"noise_{_std}_cos", f"noise_{_std}_l2"])
MODEL_ALL_KEYS = (FREQ_KEYS + DEG3_KEYS + NOISE_KEYS +
                  ["dec_cos", "dec_l2"] + PATCH_DEC_KEYS + ["C"])
MODEL_ALL_KEYS = list(dict.fromkeys(MODEL_ALL_KEYS))


# ==================== 工具 ====================

def collect_images(directory, max_n=None):
    """收集目录下的图片路径"""
    d = Path(directory)
    if not d.exists():
        return []
    paths = sorted([str(p) for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS])
    if max_n and len(paths) > max_n:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(paths), max_n, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    return paths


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
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = os.path.join(cfg.EXP_DIR, "eval_dda_coco")
    os.makedirs(eval_dir, exist_ok=True)

    # ---- 加载模型 ----
    ckpt_path = cfg.CKPT_PATH
    print(f"加载 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    dec_state = ckpt["decoder"]
    if any(k.startswith("_orig_mod.") for k in dec_state):
        dec_state = {k.replace("_orig_mod.", "", 1): v for k, v in dec_state.items()}

    model = FreqProbe().to(device)
    model.decoder.load_state_dict(dec_state)
    model.eval()
    ep = ckpt["epoch"]
    print(f"  epoch={ep}  loss={ckpt['loss']:.5f}")

    # ---- Real 数据 (COCO val2017) ----
    max_real = 1000
    real_paths = collect_images(COCO_VAL, max_n=max_real)
    if not real_paths:
        print(f"COCO val2017 不存在: {COCO_VAL}")
        return

    real_exts = Counter(os.path.splitext(p)[1].lower() for p in real_paths)
    print(f"\n{'='*80}")
    print(f"DDA-COCO 跨域验证 | Patch 级 Decoder 残差分析")
    print(f"  real: COCO val2017, {len(real_paths)} 张 (max {max_real})")
    print(f"  real 格式: {dict(real_exts)}")
    print(f"{'='*80}")

    # 提取 real 信号
    cache_real = os.path.join(eval_dir, f"coco_real_ep{ep}.npz")
    if os.path.exists(cache_real):
        real_data = {k: np.load(cache_real)[k] for k in MODEL_ALL_KEYS}
        print(f"[缓存] real: {len(real_data['C'])} 张")
    else:
        print("[提取] COCO val2017 real...")
        real_loader = make_loader(real_paths)
        real_data = extract_signals(model, real_loader, device, desc="COCO real")
        np.savez(cache_real, **real_data)
        print(f"  已缓存")

    # ---- 逐生成器评估 ----
    all_results = {}

    for gen in DDA_GENERATORS:
        gen_dir = os.path.join(DDA_ROOT, gen)
        # 尝试两种目录结构
        candidates = [gen_dir, os.path.join(gen_dir, "val2017")]
        fake_paths = []
        for c in candidates:
            fake_paths = collect_images(c, max_n=max_real)
            if fake_paths:
                break
        if not fake_paths:
            print(f"\n  跳过 {gen}: 无图片")
            continue

        fake_exts = Counter(os.path.splitext(p)[1].lower() for p in fake_paths)
        same_fmt = (set(real_exts.keys()) == set(fake_exts.keys()))

        print(f"\n{'─'*70}")
        print(f"  [{gen}] fake: {len(fake_paths)} 张, 格式: {dict(fake_exts)}")
        print(f"  格式一致: {'是' if same_fmt else '否'}")

        # 提取 fake 信号
        cache_fake = os.path.join(eval_dir, f"dda_{gen}_ep{ep}.npz")
        if os.path.exists(cache_fake):
            fake_data = {k: np.load(cache_fake)[k] for k in MODEL_ALL_KEYS}
            print(f"  [缓存] fake: {len(fake_data['C'])} 张")
        else:
            fake_loader = make_loader(fake_paths)
            fake_data = extract_signals(model, fake_loader, device, desc=f"  {gen}")
            np.savez(cache_fake, **fake_data)

        labels = np.array([0] * len(real_data["C"]) + [1] * len(fake_data["C"]))

        # 单信号评估
        gen_result = {}
        for k in EVAL_KEYS:
            auroc, aupr, acc = _metrics(labels, real_data[k], fake_data[k])
            gen_result[k] = {"auroc": round(auroc, 4), "aupr": round(aupr, 4),
                             "acc": round(acc, 4)}

        # z-score 组合
        def z_score(data, key):
            mu = real_data[key].mean()
            std = real_data[key].std().clip(min=1e-8)
            return (data[key] - mu) / std

        combos = {
            "dec_pcos_mean":      ["dec_pcos_mean"],
            "pcos_mean+q90+pl2":  ["dec_pcos_mean", "dec_pcos_q90", "dec_pl2_mean"],
            "pcos_all+spatial":   ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max",
                                   "dec_pcos_q90", "dec_spatial_corr"],
        }
        for name, keys in combos.items():
            real_sum = sum(z_score(real_data, k) for k in keys)
            fake_sum = sum(z_score(fake_data, k) for k in keys)
            a, p, ac = _metrics(labels, real_sum, fake_sum)
            gen_result[f"COMBO_{name}"] = {"auroc": round(a, 4), "aupr": round(p, 4),
                                           "acc": round(ac, 4)}

        all_results[gen] = gen_result

        # 打印核心信号
        print(f"  {'信号':<20} {'AUROC':>8}")
        print(f"  {'-'*30}")
        top_keys = ["dec_cos", "dec_pcos_mean", "dec_pcos_q90", "dec_pl2_mean",
                     "dec_spatial_corr", "jpeg_cos", "noise_0.05_cos"]
        for k in top_keys:
            if k in gen_result:
                print(f"  {k:<20} {gen_result[k]['auroc']:>8.4f}")
        for name in combos:
            ck = f"COMBO_{name}"
            print(f"  {ck:<20} {gen_result[ck]['auroc']:>8.4f}")

    # ---- 跨生成器汇总 ----
    if all_results:
        print(f"\n{'='*80}")
        print(f"DDA-COCO 跨生成器平均 (AUROC)")
        print(f"{'='*80}")

        summary_keys = EVAL_KEYS + [f"COMBO_{n}" for n in combos]
        print(f"  {'信号':<25}", end="")
        for gen in all_results:
            print(f" {gen[:8]:>8}", end="")
        print(f" {'平均':>8}")
        print(f"  {'-'*(25 + 9 * (len(all_results) + 1))}")

        for k in summary_keys:
            vals = []
            print(f"  {k:<25}", end="")
            for gen in all_results:
                if k in all_results[gen]:
                    v = all_results[gen][k]["auroc"]
                    vals.append(v)
                    print(f" {v:>8.4f}", end="")
                else:
                    print(f" {'N/A':>8}", end="")
            if vals:
                print(f" {np.mean(vals):>8.4f}", end="")
            print()

        print(f"{'='*80}")

        # 保存
        out_path = os.path.join(eval_dir, "results_dda_coco.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
