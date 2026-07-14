import argparse
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import logging
logging.getLogger("torch._inductor").setLevel(logging.CRITICAL)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from dataset import TrainDataset
from model import FreqProbe
from losses import feature_prediction_loss


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_band", type=int, default=None,
                        help="覆盖 config.py 中的 TARGET_BAND (0=B1, 1=B2, 2=B3)")
    args = parser.parse_args()

    if args.target_band is not None:
        cfg.TARGET_BAND = args.target_band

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

    model = FreqProbe().to(device)

    # 统计可训练参数（只有 decoder）
    total_params   = sum(p.numel() for p in model.parameters())
    train_params   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params  = total_params - train_params
    print(f"总参数: {total_params:,}")
    print(f"  冻结 (Backbone): {frozen_params:,}")
    print(f"  可训练 (Decoder): {train_params:,}")

    # 只编译 decoder（backbone 已经是 eval 且 no_grad）
    model.decoder = torch.compile(model.decoder, mode="reduce-overhead")
    print("Decoder 编译完成 (torch.compile)")

    # 只优化 decoder 参数
    optimizer = optim.AdamW(
        model.decoder.parameters(),
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.LR * 0.01
    )

    best_loss   = float("inf")
    start_epoch = 1
    best_ckpt   = os.path.join(cfg.EXP_DIR, "best.pt")
    last_ckpt   = os.path.join(cfg.EXP_DIR, "last.pt")

    # ---- 断点重续 ----
    if os.path.exists(last_ckpt):
        print(f"发现断点，从 {last_ckpt} 恢复...")
        ckpt = torch.load(last_ckpt, map_location=device)
        raw_state = ckpt["decoder"]
        if hasattr(model.decoder, "_orig_mod"):
            model.decoder._orig_mod.load_state_dict(raw_state)
        else:
            model.decoder.load_state_dict(raw_state)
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
        model.decoder.train()
        sum_loss = 0.0
        sum_mse  = 0.0
        sum_gram = 0.0
        n_batches = 0

        batch_bar = tqdm(loader, desc=f"Epoch {epoch:03d}/{cfg.EPOCHS}",
                         ncols=100, leave=False, unit="batch")
        for x in batch_bar:
            x = x.to(device, non_blocking=True)

            F_pred, F_target, mask = model.forward_train(
                x, target_band_idx=cfg.TARGET_BAND)
            total_loss, mse_val, gram_val = feature_prediction_loss(
                F_pred, F_target, mask, lambda_gram=cfg.LAMBDA_GRAM)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

            sum_loss += total_loss.item()
            sum_mse  += mse_val.item()
            sum_gram += gram_val.item()
            n_batches += 1
            batch_bar.set_postfix(
                loss=f"{total_loss.item():.4f}",
                mse=f"{mse_val.item():.4f}",
                gram=f"{gram_val.item():.4f}",
            )

        scheduler.step()

        avg_loss = sum_loss / n_batches
        avg_mse  = sum_mse  / n_batches
        avg_gram = sum_gram / n_batches
        lr_now   = optimizer.param_groups[0]["lr"]
        epoch_bar.set_postfix(
            loss=f"{avg_loss:.5f}",
            mse=f"{avg_mse:.4f}",
            lr=f"{lr_now:.1e}",
        )

        line = (f"Epoch {epoch:03d}/{cfg.EPOCHS} | "
                f"loss={avg_loss:.5f} | mse={avg_mse:.5f} | "
                f"gram={avg_gram:.5f} | lr={lr_now:.2e}")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        # 保存 decoder 权重（去掉 compile 前缀）
        dec_state = model.decoder.state_dict()
        dec_state = {
            k.replace("_orig_mod.", "", 1): v
            for k, v in dec_state.items()
        }

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":   epoch,
                "decoder": dec_state,
                "loss":    avg_loss,
                "target_band": cfg.TARGET_BAND,
                "backbone":    cfg.BACKBONE_NAME,
            }, best_ckpt)
            tqdm.write(f"  [Epoch {epoch:03d}] 最优 checkpoint 已保存, loss={avg_loss:.5f}")

        torch.save({
            "epoch":       epoch,
            "decoder":     dec_state,
            "optimizer":   optimizer.state_dict(),
            "scheduler":   scheduler.state_dict(),
            "best_loss":   best_loss,
            "target_band": cfg.TARGET_BAND,
            "backbone":    cfg.BACKBONE_NAME,
        }, last_ckpt)


if __name__ == "__main__":
    train()
