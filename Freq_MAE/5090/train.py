import argparse
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import logging
# 抑制 torch.compile autotuning 的 verbose 输出
# 那些 E0406 行不是真实错误，只是某些过大的 Triton 配置被跳过
logging.getLogger("torch._inductor").setLevel(logging.CRITICAL)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from dataset import TrainDataset
from model import FreqMAE
from losses import gaussian_nll


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--blur_sigma", type=float, default=None,
                        help="覆盖 config.py 中的 BLUR_SIGMA")
    args = parser.parse_args()

    if args.blur_sigma is not None:
        cfg.BLUR_SIGMA = args.blur_sigma
        cfg.EXP_DIR = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f"experiments_sigma{args.blur_sigma}"
        )

    # ---- 5090 优化：TF32 + cuDNN benchmark ----
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    log_path = os.path.join(cfg.EXP_DIR, "logs.txt")

    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    dataset = TrainDataset()
    loader  = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    print(f"每 epoch 批次数: {len(loader)}")

    model = FreqMAE().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FreqMAE 可训练参数: {n_params:,}")

    # ---- 5090 优化：torch.compile（reduce-overhead = CUDA Graph，不保留大量编译缓存） ----
    # max-autotune 会将数百个 Triton 内核缓存在显存中（~24GB），导致 OOM
    # reduce-overhead 使用 CUDA Graph，性能接近，显存占用正常
    print("编译模型 (torch.compile mode=reduce-overhead)...")
    model = torch.compile(model, mode="reduce-overhead")
    print("编译完成")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.LR * 0.01
    )

    best_loss  = float("inf")
    start_epoch = 1
    best_ckpt  = os.path.join(cfg.EXP_DIR, "best.pt")
    last_ckpt  = os.path.join(cfg.EXP_DIR, "last.pt")

    # ---- 断点重续 ----
    if os.path.exists(last_ckpt):
        print(f"发现断点，从 {last_ckpt} 恢复...")
        ckpt = torch.load(last_ckpt, map_location=device)
        raw_state = ckpt["model"]
        # torch.compile 会在 key 前加 _orig_mod.，加载到未编译模型直接用原始 key
        model._orig_mod.load_state_dict(raw_state) if hasattr(model, "_orig_mod") \
            else model.load_state_dict(raw_state)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt["best_loss"]
        print(f"  已恢复至 epoch={ckpt['epoch']}，best_loss={best_loss:.5f}，"
              f"从 epoch={start_epoch} 继续")
    else:
        print("未发现断点，从头开始训练")

    epoch_bar = tqdm(range(start_epoch, cfg.EPOCHS + 1), desc="训练进度",
                     ncols=100, unit="epoch")

    for epoch in epoch_bar:
        model.train()
        sum_loss = 0.0
        n_batches = 0

        batch_bar = tqdm(loader, desc=f"Epoch {epoch:03d}/{cfg.EPOCHS}",
                         ncols=100, leave=False, unit="batch")
        for x in batch_bar:
            x = x.to(device, non_blocking=True)

            mu, log_sigma, h_gt, mask = model(x)
            loss = gaussian_nll(mu, log_sigma, h_gt, mask)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

            sum_loss  += loss.item()
            n_batches += 1
            batch_bar.set_postfix(nll=f"{loss.item():.4f}")

        scheduler.step()

        avg_loss = sum_loss / n_batches
        lr_now   = optimizer.param_groups[0]["lr"]
        epoch_bar.set_postfix(avg_nll=f"{avg_loss:.5f}", lr=f"{lr_now:.1e}")

        line = (f"Epoch {epoch:03d}/{cfg.EPOCHS} | "
                f"nll={avg_loss:.5f} | lr={lr_now:.2e}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        # 去掉 _orig_mod. 前缀，保存原始权重
        raw_state = {
            k.replace("_orig_mod.", "", 1): v
            for k, v in model.state_dict().items()
        }

        # 先判断是否最优，再保存断点（确保 best_loss 是本 epoch 更新后的值）
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":      epoch,
                "model":      raw_state,
                "loss":       avg_loss,
                "blur_sigma": cfg.BLUR_SIGMA,
            }, best_ckpt)
            tqdm.write(f"  [Epoch {epoch:03d}] 最优 checkpoint 已保存, nll={avg_loss:.5f}")

        # 每 epoch 保存断点（包含优化器和调度器状态，best_loss 已是最新值）
        torch.save({
            "epoch":      epoch,
            "model":      raw_state,
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
            "best_loss":  best_loss,
            "blur_sigma": cfg.BLUR_SIGMA,
        }, last_ckpt)


if __name__ == "__main__":
    train()
