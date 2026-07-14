"""
鲁棒性测试脚本
对 GenImage val 的 real/fake 图片施加后处理扰动，测试各信号在扰动下的 AUROC 衰减

扰动类型:
  1. JPEG 压缩 (q=95, 85, 75, 50)
  2. 高斯模糊 (sigma=0.5, 1.0, 2.0, 4.0)
  3. 缩放 (factor=0.75, 0.5, 0.25)
  4. 高斯噪声 (std=0.01, 0.03, 0.05)

输出: 每种扰动 x 每个信号的 AUROC，与 clean baseline 对比

用法:
    python eval_robustness.py
"""

import os
import io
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
import torch.nn.functional as F_torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

import config as cfg
from dataset import _collect_image_paths
from model import FreqProbe

# ==================== 信号定义 ====================

# 重点关注的信号
CORE_KEYS = [
    "dec_cos", "dec_pcos_mean", "dec_pcos_q90", "dec_pl2_mean",
    "dec_spatial_corr",
    "noise_0.05_cos", "jpeg_cos", "freq_1_cos", "C",
]

# 模型输出全量 key
FREQ_KEYS = ["freq_0_cos", "freq_0_l2", "freq_1_cos", "freq_1_l2",
             "freq_2_cos", "freq_2_l2"]
DEG3_KEYS = ["jpeg_cos", "jpeg_l2", "blur_cos", "blur_l2",
             "resize_cos", "resize_l2"]
NOISE_KEYS = []
for _std in cfg.NOISE_STDS:
    NOISE_KEYS.extend([f"noise_{_std}_cos", f"noise_{_std}_l2"])
DEC_GLOBAL_KEYS = ["dec_cos", "dec_l2"]
DEC_PATCH_KEYS = ["dec_pcos_mean", "dec_pcos_std", "dec_pcos_max", "dec_pcos_q90",
                  "dec_pl2_mean", "dec_pl2_std", "dec_pl2_max",
                  "dec_spatial_corr"]
SCALAR_KEYS = ["C"]
MODEL_ALL_KEYS = (FREQ_KEYS + DEG3_KEYS + NOISE_KEYS +
                  DEC_GLOBAL_KEYS + DEC_PATCH_KEYS + SCALAR_KEYS)

# z-score 组合
COMBO_DEFS = {
    "WSUM_NOISE": [f"noise_{s}_cos" for s in cfg.NOISE_STDS],
    "WSUM_DEC":   ["dec_pcos_mean", "dec_pcos_q90", "dec_pl2_mean"],
}


# ==================== 扰动定义 ====================

def perturb_jpeg(img_pil, quality):
    """PIL Image -> JPEG 压缩 -> PIL Image"""
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def perturb_blur(img_tensor, sigma):
    """(C, H, W) tensor -> 高斯模糊 -> tensor"""
    ks = int(6 * sigma + 1) | 1
    pad = ks // 2
    x = img_tensor.unsqueeze(0)
    # 构建高斯核
    coords = torch.arange(ks, dtype=torch.float32) - pad
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    gx = g.view(1, 1, 1, -1).expand(3, -1, -1, -1)
    gy = g.view(1, 1, -1, 1).expand(3, -1, -1, -1)
    x = F_torch.pad(x, [pad, pad, pad, pad], mode="reflect")
    x = F_torch.conv2d(x, gx, groups=3)
    x = F_torch.conv2d(x, gy, groups=3)
    return x.squeeze(0)


def perturb_resize(img_tensor, factor):
    """(C, H, W) tensor -> 缩放再放大 -> tensor"""
    _, h, w = img_tensor.shape
    small = F_torch.interpolate(img_tensor.unsqueeze(0),
                                scale_factor=factor, mode="bilinear",
                                align_corners=False)
    back = F_torch.interpolate(small, size=(h, w), mode="bilinear",
                               align_corners=False)
    return back.squeeze(0)


def perturb_noise(img_tensor, std):
    """(C, H, W) tensor -> 加高斯噪声 -> tensor"""
    return img_tensor + torch.randn_like(img_tensor) * std


# ==================== 数据集 ====================

class PerturbedEvalDataset(Dataset):
    """带后处理扰动的评估数据集"""

    def __init__(self, paths, perturb_type=None, perturb_param=None):
        self.paths = paths
        self.perturb_type = perturb_type
        self.perturb_param = perturb_param

        self.pre_transform = T.Compose([
            T.Resize(cfg.IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(cfg.IMG_SIZE),
        ])
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (cfg.IMG_SIZE, cfg.IMG_SIZE))

        img = self.pre_transform(img)

        # JPEG 扰动在 PIL 空间做 (压缩前)
        if self.perturb_type == "jpeg":
            img = perturb_jpeg(img, self.perturb_param)

        x = self.to_tensor(img)

        # 像素空间扰动 (归一化前)
        if self.perturb_type == "blur":
            x = perturb_blur(x, self.perturb_param)
        elif self.perturb_type == "resize":
            x = perturb_resize(x, self.perturb_param)
        elif self.perturb_type == "noise":
            x = perturb_noise(x, self.perturb_param)
            x = x.clamp(0, 1)

        x = self.normalize(x)
        return x


# ==================== 扰动配置 ====================

PERTURBATIONS = [
    ("clean",  None,    None),
    ("jpeg",   "jpeg",  95),
    ("jpeg",   "jpeg",  85),
    ("jpeg",   "jpeg",  75),
    ("jpeg",   "jpeg",  50),
    ("blur",   "blur",  0.5),
    ("blur",   "blur",  1.0),
    ("blur",   "blur",  2.0),
    ("blur",   "blur",  4.0),
    ("resize", "resize", 0.75),
    ("resize", "resize", 0.5),
    ("resize", "resize", 0.25),
    ("noise",  "noise", 0.01),
    ("noise",  "noise", 0.03),
    ("noise",  "noise", 0.05),
]


# ==================== 工具 ====================

def _metrics(labels, real_score, fake_score):
    all_score = np.concatenate([real_score, fake_score])
    auroc = float(roc_auc_score(labels, all_score))
    aupr  = float(average_precision_score(labels, all_score))
    fpr, tpr, thresholds = roc_curve(labels, all_score)
    best_idx = np.argmax(tpr - fpr)
    preds = (all_score >= thresholds[best_idx]).astype(int)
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


def make_loader(paths, perturb_type=None, perturb_param=None):
    ds = PerturbedEvalDataset(paths, perturb_type, perturb_param)
    return DataLoader(ds, batch_size=cfg.EVAL_BATCH, shuffle=False,
                      num_workers=cfg.NUM_WORKERS, pin_memory=True,
                      persistent_workers=True, prefetch_factor=4)


def collect_val_paths(gen):
    """收集 GenImage val 的 real/fake 路径"""
    real_dir = os.path.join(cfg.GENIMAGE_TINY_DIR, gen, "val", "nature")
    fake_dir = os.path.join(cfg.GENIMAGE_TINY_DIR, gen, "val", "ai")
    real_paths = _collect_image_paths([real_dir])
    fake_paths = _collect_image_paths([fake_dir])
    return real_paths, fake_paths


# ==================== 主函数 ====================

def main():
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_dir = os.path.join(cfg.EXP_DIR, "eval_robustness")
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

    # ---- 选择测试生成器 (取 2 个代表: 1 个强 + 1 个弱) ----
    test_gens = ["imagenet_ai_0419_biggan", "imagenet_ai_0424_sdv5"]
    test_gens = [g for g in test_gens
                 if any(collect_val_paths(g))]
    if not test_gens:
        test_gens = [g for g in cfg.GENIMAGE_GENERATORS
                     if any(collect_val_paths(g))][:2]

    print(f"\n鲁棒性测试生成器: {test_gens}")
    print(f"扰动数量: {len(PERTURBATIONS)}")
    print(f"核心信号: {CORE_KEYS}")

    # ---- 逐生成器 x 逐扰动 ----
    all_results = {}

    for gen in test_gens:
        real_paths, fake_paths = collect_val_paths(gen)
        if not real_paths or not fake_paths:
            continue

        print(f"\n{'='*80}")
        print(f"  [{gen}] real={len(real_paths)} fake={len(fake_paths)}")
        print(f"{'='*80}")

        gen_results = {}

        for p_name, p_type, p_param in PERTURBATIONS:
            tag = f"{p_name}_{p_param}" if p_param is not None else "clean"

            print(f"\n  -- 扰动: {tag}")
            real_loader = make_loader(real_paths, p_type, p_param)
            fake_loader = make_loader(fake_paths, p_type, p_param)

            real_data = extract_signals(model, real_loader, device, desc=f"    real")
            fake_data = extract_signals(model, fake_loader, device, desc=f"    fake")

            labels = np.array([0] * len(real_data["C"]) + [1] * len(fake_data["C"]))

            row = {}
            for k in CORE_KEYS:
                auroc, _, _ = _metrics(labels, real_data[k], fake_data[k])
                row[k] = round(auroc, 4)

            # z-score 组合
            for combo_name, combo_keys in COMBO_DEFS.items():
                # 用 clean real 的 mean/std 并不可用 (无缓存)，直接用当前 real
                real_sum = np.zeros(len(real_data["C"]))
                fake_sum = np.zeros(len(fake_data["C"]))
                for ck in combo_keys:
                    mu = real_data[ck].mean()
                    std = real_data[ck].std().clip(min=1e-8)
                    real_sum += (real_data[ck] - mu) / std
                    fake_sum += (fake_data[ck] - mu) / std
                auroc, _, _ = _metrics(labels, real_sum, fake_sum)
                row[combo_name] = round(auroc, 4)

            gen_results[tag] = row

            # 打印
            parts = [f"    {tag:<15}"]
            for k in CORE_KEYS[:5] + list(COMBO_DEFS.keys()):
                if k in row:
                    parts.append(f"{k[:12]}={row[k]:.3f}")
            print("  ".join(parts))

        all_results[gen] = gen_results

    # ---- 汇总表格 ----
    report_keys = CORE_KEYS + list(COMBO_DEFS.keys())

    for gen, gen_res in all_results.items():
        print(f"\n{'='*100}")
        print(f"  鲁棒性汇总: [{gen}]")
        print(f"{'='*100}")

        # 表头
        header = f"  {'扰动':<16}"
        for k in report_keys:
            header += f" {k[:14]:>14}"
        print(header)
        print(f"  {'-'*(16 + 15 * len(report_keys))}")

        clean_row = gen_res.get("clean", {})

        for tag, row in gen_res.items():
            line = f"  {tag:<16}"
            for k in report_keys:
                v = row.get(k, float("nan"))
                # 与 clean 对比
                cv = clean_row.get(k, float("nan"))
                delta = v - cv if tag != "clean" else 0.0
                if tag == "clean":
                    line += f" {v:>14.4f}"
                else:
                    sign = "+" if delta >= 0 else ""
                    line += f" {v:.3f}({sign}{delta:.3f})"
                    # 对齐到 14 字符
                    line = line[:-len(f" {v:.3f}({sign}{delta:.3f})")] + \
                           f" {f'{v:.3f}({sign}{delta:.3f})':>14}"
            print(line)

        print(f"{'='*100}")

    # ---- 保存 ----
    out_path = os.path.join(eval_dir, "results_robustness.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
