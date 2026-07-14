"""
Phase 0: 轨道几何信号快速验证

在 Chameleon 跨域数据集上提取 Module B (轨道几何) 信号,
验证中间层特征是否对 real/fake 有区分力。

不需要训练任何模型, 仅使用冻结的 DINOv2 backbone。

用法:
    python phase0_validate.py
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

os.environ["OMP_NUM_THREADS"]     = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"]     = "4"

import config as cfg
from dataset import EvalDataset, collect_chameleon_paths, collect_val_paths
from model import RDFModel


def extract_orbit_signals(model, loader, device):
    """提取所有轨道几何信号, 返回 dict of numpy arrays"""
    all_signals = {}
    for x in tqdm(loader, desc="提取特征", ncols=90, leave=False):
        x = x.to(device, non_blocking=True)
        signals = model.compute_orbit_only(x)
        for k, v in signals.items():
            if k not in all_signals:
                all_signals[k] = []
            all_signals[k].append(v.cpu().numpy())

    return {k: np.concatenate(v) for k, v in all_signals.items()}


def compute_auroc(real_scores, fake_scores):
    """计算 AUROC, 自动处理方向"""
    labels = np.concatenate([np.zeros(len(real_scores)), np.ones(len(fake_scores))])
    scores = np.concatenate([real_scores, fake_scores])
    auc = roc_auc_score(labels, scores)
    return max(auc, 1.0 - auc)


def evaluate_dataset(model, real_paths, fake_paths, device, name="Dataset"):
    """在指定数据集上评估轨道几何信号"""
    n_real = len(real_paths)
    n_fake = len(fake_paths)
    if n_real == 0 or n_fake == 0:
        print(f"  [{name}] 数据不足: real={n_real}, fake={n_fake}")
        return {}

    # 限制数量, 加速验证
    max_n = 500
    if n_real > max_n:
        real_paths = real_paths[:max_n]
    if n_fake > max_n:
        fake_paths = fake_paths[:max_n]
    n_real = len(real_paths)
    n_fake = len(fake_paths)

    print(f"\n{'='*70}")
    print(f"  [{name}] real={n_real}, fake={n_fake}")
    print(f"{'='*70}")

    real_loader = DataLoader(EvalDataset(real_paths), batch_size=cfg.EVAL_BATCH,
                             num_workers=4, pin_memory=True)
    fake_loader = DataLoader(EvalDataset(fake_paths), batch_size=cfg.EVAL_BATCH,
                             num_workers=4, pin_memory=True)

    print("  提取 real 特征...")
    real_signals = extract_orbit_signals(model, real_loader, device)
    print("  提取 fake 特征...")
    fake_signals = extract_orbit_signals(model, fake_loader, device)

    keys = sorted(real_signals.keys())
    results = {}

    # 分组输出
    groups = {
        "全局余弦相似度": [k for k in keys if k.startswith("og_cos_")],
        "全局对齐度":     [k for k in keys if k.startswith("og_align_")],
        "全局幅度比":     [k for k in keys if k.startswith("og_mag_")],
        "Patch余弦均值":  [k for k in keys if k.startswith("op_cos_") and k.endswith("_mean")],
        "Patch余弦标准差":[k for k in keys if k.startswith("op_cos_") and k.endswith("_std")],
        "Patch对齐均值":  [k for k in keys if k.startswith("op_align_") and k.endswith("_mean")],
        "Patch对齐标准差":[k for k in keys if k.startswith("op_align_") and k.endswith("_std")],
        "首尾跨度":       [k for k in keys if k.startswith("orbit_span")],
    }

    for group_name, group_keys in groups.items():
        if not group_keys:
            continue
        print(f"\n  -- {group_name} --")
        for k in group_keys:
            real_vals = real_signals[k]
            fake_vals = fake_signals[k]
            auc = compute_auroc(real_vals, fake_vals)
            r_mean = real_vals.mean()
            f_mean = fake_vals.mean()
            diff = f_mean - r_mean
            results[k] = auc
            print(f"    {k:30s}  AUROC={auc:.4f}  "
                  f"real={r_mean:.6f}  fake={f_mean:.6f}  diff={diff:+.6f}")

    # 汇总 top 信号
    print(f"\n  -- Top 10 信号 --")
    sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    for k, auc in sorted_results[:10]:
        print(f"    {k:30s}  AUROC={auc:.4f}")

    return results


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Hook 层: {cfg.HOOK_LAYERS}")
    print("加载 backbone (无需训练好的预测器)...")

    model = RDFModel().to(device)
    model.eval()

    all_results = {}

    # 1. Chameleon 跨域验证
    real_paths, fake_paths = collect_chameleon_paths()
    if real_paths and fake_paths:
        res = evaluate_dataset(model, real_paths, fake_paths, device, "Chameleon")
        all_results["Chameleon"] = res

    # 2. GenImage 源域验证 (选 1 个生成器)
    for gen in ["imagenet_ai_0424_sdv5", "imagenet_ai_0419_biggan"]:
        try:
            real_paths, fake_paths = collect_val_paths(gen)
            if real_paths and fake_paths:
                short = gen.replace("imagenet_", "")
                res = evaluate_dataset(model, real_paths, fake_paths, device,
                                       f"GenImage-{short}")
                all_results[gen] = res
        except Exception as e:
            print(f"  跳过 {gen}: {e}")

    # 3. 总结
    print(f"\n{'='*70}")
    print(f"  Phase 0 验证总结")
    print(f"{'='*70}")

    for ds_name, res in all_results.items():
        if not res:
            continue
        top3 = sorted(res.items(), key=lambda x: x[1], reverse=True)[:3]
        best_auc = top3[0][1] if top3 else 0
        print(f"\n  [{ds_name}] 最强信号 AUROC = {best_auc:.4f}")
        for k, auc in top3:
            print(f"    {k:30s}  {auc:.4f}")

    # 决策建议
    chameleon_res = all_results.get("Chameleon", {})
    if chameleon_res:
        best_auc = max(chameleon_res.values())
        print(f"\n  决策:")
        if best_auc >= 0.60:
            print(f"    Chameleon 最强信号 AUROC = {best_auc:.4f} >= 0.60")
            print(f"    信号存在, 建议继续 Phase 1 (训练跨层预测器)")
        elif best_auc >= 0.55:
            print(f"    Chameleon 最强信号 AUROC = {best_auc:.4f}, 信号微弱")
            print(f"    Module B 单独较弱, 但 Module A (跨层预测器) 仍值得尝试")
        else:
            print(f"    Chameleon 最强信号 AUROC = {best_auc:.4f} < 0.55")
            print(f"    轨道几何信号极弱, 需要重新评估方向")


if __name__ == "__main__":
    main()
