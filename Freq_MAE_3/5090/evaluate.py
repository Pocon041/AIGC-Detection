"""
FreqMAE v3（频域 Mask MAE）推理评估脚本

架构区别
--------
v2: Encoder 只看 L，H_visible 在 Decoder 侧注入
v3: Encoder 输入 x_mix = L + visible_H，H_override 直接改变 Encoder 输入

信号说明
--------
NLL    : K 次随机频域 mask 的平均负对数似然。
         masked 位置只保留低频（高频被擦除），模型预测 masked H。
         检验方向：双侧（|z| > 阈值）。

CONS   : 跨 mask 一致性分数 Δ。
         对每张图运行 N_CONSISTENCY_PAIRS 对互补 mask（A, B）：
           真实前向: mask=A 用真实 H_B 作 Encoder 上下文 → μ_A^real
                     mask=B 用真实 H_A 作 Encoder 上下文 → μ_B^real
           虚拟前向: mask=A 用 μ_B^real 作 Encoder 上下文 → μ_A^virtual
                     mask=B 用 μ_A^real 作 Encoder 上下文 → μ_B^virtual
           Δ = Σ [NLL(H_A|μ_A^virtual) - NLL(H_A|μ_A^real)]
             + Σ [NLL(H_B|μ_B^virtual) - NLL(H_B|μ_B^real)]
         v3 中 H_override 影响 Encoder 输入层，因此 CONS 敏感度更高。
         检验方向：双侧（|z| > 阈值）。

COMB   : GMM 联合密度估计（NLL, CONS），负对数似然作为综合分数。
"""

import os
import json
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"]   = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"
os.environ["OMP_NUM_THREADS"]        = "4"
os.environ["OPENBLAS_NUM_THREADS"]   = "4"
os.environ["MKL_NUM_THREADS"]        = "4"
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.mixture import GaussianMixture

import config as cfg
from dataset import EvalDataset, collect_calib_paths, collect_val_paths
from model import FreqMAE
from losses import image_nll_scores


# ==================== NLL 评分 ====================

@torch.no_grad()
def compute_nll_scores(model: FreqMAE, loader: DataLoader,
                       device: torch.device, desc: str = "") -> np.ndarray:
    """K 次随机 mask 的 NLL 均值，返回 (n_images,) numpy array。"""
    scores = []
    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        nll_accum = None
        for _ in range(cfg.N_EVAL_MASKS):
            mu, log_sigma, h_gt, mask = model(imgs)
            s = image_nll_scores(mu, log_sigma, h_gt, mask).cpu().numpy()
            nll_accum = s if nll_accum is None else nll_accum + s
        scores.append(nll_accum / cfg.N_EVAL_MASKS)
    return np.concatenate(scores)


# ==================== 跨 mask 一致性评分 ====================

@torch.no_grad()
def compute_consistency_scores(model: FreqMAE, loader: DataLoader,
                                device: torch.device, desc: str = "") -> np.ndarray:
    """
    跨 mask 一致性分数 Δ，返回 (n_images,) numpy array。

    对每张图跑 N_CONSISTENCY_PAIRS 对互补 mask；每对 4 次 forward：
      Pass 1/2: 用真实 H 作可见上下文
      Pass 3/4: 用对侧预测 μ 作虚拟上下文
    Δ = NLL 在虚拟上下文下的值 − 在真实上下文下的值（取两个方向之和）
    真实图 Δ ≈ 0；AI 图 Δ 偏大（先验与实际不吻合）。
    """
    scores = []
    N = model.n_patches

    for imgs in tqdm(loader, desc=desc, ncols=100, leave=False, unit="batch"):
        imgs = imgs.to(device, non_blocking=True)
        B    = imgs.shape[0]
        delta_accum = None

        for _ in range(cfg.N_CONSISTENCY_PAIRS):
            # 生成互补 mask：A 遮前半，B 遮后半（各 50%）
            noise  = torch.rand(B, N, device=device)
            ids    = torch.argsort(noise, dim=1)
            mask_A = torch.zeros(B, N, dtype=torch.bool, device=device)
            mask_A.scatter_(1, ids[:, :N // 2], True)
            mask_B = ~mask_A

            # Pass 1: mask=A，可见=真实 H_B → 预测 A
            mu_A_real, lsig_A_real, h_gt, _ = model(imgs, mask=mask_A)
            # Pass 2: mask=B，可见=真实 H_A → 预测 B
            mu_B_real, lsig_B_real, _,    _ = model(imgs, mask=mask_B)

            # Pass 3: mask=A，可见=μ_B^real（虚拟） → 预测 A
            mu_A_virt, lsig_A_virt, _, _ = model(imgs, mask=mask_A,
                                                  H_override=mu_B_real.detach())
            # Pass 4: mask=B，可见=μ_A^real（虚拟） → 预测 B
            mu_B_virt, lsig_B_virt, _, _ = model(imgs, mask=mask_B,
                                                  H_override=mu_A_real.detach())

            # NLL on masked patches：真实上下文 vs 虚拟上下文
            nll_A_real = image_nll_scores(mu_A_real, lsig_A_real, h_gt, mask_A)
            nll_A_virt = image_nll_scores(mu_A_virt, lsig_A_virt, h_gt, mask_A)
            nll_B_real = image_nll_scores(mu_B_real, lsig_B_real, h_gt, mask_B)
            nll_B_virt = image_nll_scores(mu_B_virt, lsig_B_virt, h_gt, mask_B)

            # Δ per image（两个方向之和）
            delta = ((nll_A_virt - nll_A_real) + (nll_B_virt - nll_B_real)).cpu().numpy()
            delta_accum = delta if delta_accum is None else delta_accum + delta

        scores.append(delta_accum / cfg.N_CONSISTENCY_PAIRS)
    return np.concatenate(scores)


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

    print("=" * 70)
    print("FreqMAE v3 评估（频域 Mask MAE · NLL + CONS + GMM-COMB）")
    print("-" * 70)
    print("NLL  : 高频 NLL 均值，双侧 z 检验")
    print("CONS : 跨 mask 一致性 Δ，双侧 z 检验（Δ 大 = AI 图）")
    print("COMB : GMM 联合密度估计，综合分数")
    print("=" * 70)

    # ---- 加载模型 ----
    print(f"\n加载 checkpoint: {ckpt_path}")
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model = FreqMAE().to(device).eval()
    model.load_state_dict(state)
    print(f"  epoch={ckpt['epoch']}  nll={ckpt['loss']:.5f}  "
          f"blur_sigma={ckpt.get('blur_sigma', cfg.BLUR_SIGMA)}")

    # ---- 校准集：按 epoch 命名缓存，避免跨 checkpoint 复用 ----
    epoch_tag  = ckpt["epoch"]
    nll_cache  = os.path.join(eval_dir, f"calib_nll_ep{epoch_tag}.npy")
    cons_cache = os.path.join(eval_dir, f"calib_cons_ep{epoch_tag}.npy")

    if os.path.exists(nll_cache) and os.path.exists(cons_cache):
        calib_nll  = np.load(nll_cache)
        calib_cons = np.load(cons_cache)
        print(f"\n[校准] 加载缓存: {len(calib_nll)} 张")
    else:
        print("\n[校准] 计算校准集分数...")
        calib_paths  = collect_calib_paths()
        calib_loader = make_loader(calib_paths)
        calib_nll  = compute_nll_scores(
            model, calib_loader, device, desc="校准 NLL")
        calib_cons = compute_consistency_scores(
            model, calib_loader, device, desc="校准 CONS")
        np.save(nll_cache,  calib_nll)
        np.save(cons_cache, calib_cons)

    # 校准分布统计
    nll_mu,  nll_std  = float(calib_nll.mean()),  float(calib_nll.std())
    cons_mu, cons_std = float(calib_cons.mean()), float(calib_cons.std())
    # 防止 std≈0 时除零（epoch 早期模型尚未学到有效高频关系时 delta≈0）
    nll_std  = max(nll_std,  1e-6)
    cons_std = max(cons_std, 1e-6)
    z_thr = norm.ppf(1.0 - cfg.CONFORMAL_ALPHA / 2)   # 1.96

    print(f"  NLL  : n={len(calib_nll)}  mean={nll_mu:.4f}  std={nll_std:.6f}")
    print(f"  CONS : mean={cons_mu:.4f}  std={cons_std:.6f}  |z| 阈值={z_thr:.3f}")

    # 拟合 GMM（K=cfg.GMM_K）对 (NLL, CONS) 联合分布建模
    calib_feat = np.stack([calib_nll, calib_cons], axis=1)   # (N, 2)
    gmm = GaussianMixture(
        n_components=cfg.GMM_K,
        covariance_type="full",
        random_state=42,
        max_iter=200,
    )
    gmm.fit(calib_feat)
    comb_calib = -gmm.score_samples(calib_feat)              # 负对数似然，越大越 OOD
    comb_thr   = float(np.percentile(comb_calib, 100 * (1 - cfg.CONFORMAL_ALPHA)))
    print(f"  COMB : GMM K={cfg.GMM_K}，95th pct 阈值={comb_thr:.3f}")

    def to_z_nll(s):  return np.abs((s - nll_mu)  / nll_std)
    def to_z_cons(s): return np.abs((s - cons_mu) / cons_std)
    def to_gmm_comb(s_nll, s_cons):
        feat = np.stack([s_nll, s_cons], axis=1)
        return -gmm.score_samples(feat)

    # ---- 逐生成器评估 ----
    results = {}
    valid_gens = [g for g in cfg.GENIMAGE_GENERATORS
                  if any(collect_val_paths(g))]

    gen_bar = tqdm(valid_gens, desc="评估生成器", ncols=100, unit="gen")

    for gen in gen_bar:
        gen_bar.set_description(f"评估 [{gen}]")
        real_paths, fake_paths = collect_val_paths(gen)
        if not real_paths or not fake_paths:
            tqdm.write(f"  跳过 {gen}：路径为空")
            continue

        real_loader = make_loader(real_paths)
        fake_loader = make_loader(fake_paths)

        real_nll  = compute_nll_scores(model, real_loader, device, desc="  real-NLL")
        fake_nll  = compute_nll_scores(model, fake_loader, device, desc="  fake-NLL")
        real_cons = compute_consistency_scores(model, real_loader, device, desc="  real-CONS")
        fake_cons = compute_consistency_scores(model, fake_loader, device, desc="  fake-CONS")

        # z 归一化
        real_z_nll  = to_z_nll(real_nll);   fake_z_nll  = to_z_nll(fake_nll)
        real_z_cons = to_z_cons(real_cons);  fake_z_cons = to_z_cons(fake_cons)
        real_z_comb = to_gmm_comb(real_nll, real_cons)
        fake_z_comb = to_gmm_comb(fake_nll, fake_cons)

        labels = np.array([0] * len(real_nll) + [1] * len(fake_nll))

        def _metrics(real_z, fake_z, thr):
            all_z = np.concatenate([real_z, fake_z])
            auroc = float(roc_auc_score(labels, all_z))
            aupr  = float(average_precision_score(labels, all_z))
            tp_r  = int((real_z <  thr).sum())
            tp_f  = int((fake_z >= thr).sum())
            acc   = (tp_r + tp_f) / len(labels)
            return auroc, aupr, acc

        auroc_nll,  aupr_nll,  acc_nll  = _metrics(real_z_nll,  fake_z_nll,  z_thr)
        auroc_cons, aupr_cons, acc_cons = _metrics(real_z_cons, fake_z_cons, z_thr)
        auroc_comb, aupr_comb, acc_comb = _metrics(real_z_comb, fake_z_comb, comb_thr)

        results[gen] = {
            "nll":  {"auroc": round(auroc_nll,  4), "aupr": round(aupr_nll,  4),
                     "acc":   round(acc_nll,  4),
                     "gap":   round(float(fake_nll.mean() - real_nll.mean()), 4),
                     "z_real": round(float(real_z_nll.mean()),  4),
                     "z_fake": round(float(fake_z_nll.mean()),  4)},
            "cons": {"auroc": round(auroc_cons, 4), "aupr": round(aupr_cons, 4),
                     "acc":   round(acc_cons, 4),
                     "gap":   round(float(fake_cons.mean() - real_cons.mean()), 4),
                     "z_real": round(float(real_z_cons.mean()), 4),
                     "z_fake": round(float(fake_z_cons.mean()), 4)},
            "comb": {"auroc": round(auroc_comb, 4), "aupr": round(aupr_comb, 4),
                     "acc":   round(acc_comb, 4)},
        }

        tqdm.write(
            f"  {gen[:28]:<28} "
            f"NLL  AUROC={auroc_nll:.3f} AUPR={aupr_nll:.3f} ACC={acc_nll:.3f} | "
            f"CONS AUROC={auroc_cons:.3f} AUPR={aupr_cons:.3f} ACC={acc_cons:.3f} | "
            f"COMB AUROC={auroc_comb:.3f} AUPR={aupr_comb:.3f} ACC={acc_comb:.3f}"
        )

    # ---- 汇总 ----
    if results:
        print("\n" + "=" * 70)
        print("平均结果")
        print("-" * 70)
        for sig in ("nll", "cons", "comb"):
            vals_auroc = [v[sig]["auroc"] for v in results.values()]
            vals_aupr  = [v[sig]["aupr"]  for v in results.values()]
            vals_acc   = [v[sig]["acc"]   for v in results.values()]
            print(f"  {sig.upper():<5} AUROC={np.mean(vals_auroc):.4f}  "
                  f"AUPR={np.mean(vals_aupr):.4f}  ACC={np.mean(vals_acc):.4f}")
        print("=" * 70)

        summary = {}
        for sig in ("nll", "cons", "comb"):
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
