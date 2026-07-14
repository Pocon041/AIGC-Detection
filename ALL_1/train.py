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
from model import RDFModel
from losses import combined_predictor_loss


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    if args.epochs is not None:
        cfg.EPOCHS = args.epochs

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    torch.backends.cudnn.benchmark        = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    log_path = os.path.join(cfg.EXP_DIR, "logs.txt")

    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB"
              if hasattr(torch.cuda.get_device_properties(0), 'total_mem')
              else f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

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

    model = RDFModel().to(device)

    total_params  = sum(p.numel() for p in model.parameters())
    train_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - train_params
    print(f"总参数: {total_params:,}")
    print(f"  冻结 (Backbone): {frozen_params:,}")
    print(f"  可训练 (Predictors): {train_params:,}")

    for key in model.predictor_pairs:
        src, tgt = key
        p = model.predictors[f"pred_{src}_{tgt}"]
        n = sum(pp.numel() for pp in p.parameters())
        print(f"    pred_{src}->{tgt}: {n:,} 参数")

    # 编译所有预测器
    for key_name in model.predictors:
        model.predictors[key_name] = torch.compile(
            model.predictors[key_name], mode="reduce-overhead")
    print("所有预测器已编译 (torch.compile)")

    trainable_params = []
    for p in model.predictors.parameters():
        if p.requires_grad:
            trainable_params.append(p)

    optimizer = optim.AdamW(
        trainable_params,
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

    if os.path.exists(last_ckpt):
        print(f"发现断点, 从 {last_ckpt} 恢复...")
        ckpt = torch.load(last_ckpt, map_location=device)
        raw_state = ckpt["predictors"]
        # torch.compile 兼容
        current_state = model.predictors.state_dict()
        cleaned = {}
        for k, v in raw_state.items():
            ck = k.replace("_orig_mod.", "")
            if ck in current_state or k in current_state:
                cleaned[ck if ck in current_state else k] = v
        model.predictors.load_state_dict(cleaned, strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt["best_loss"]
        print(f"  已恢复至 epoch={ckpt['epoch']}, best_loss={best_loss:.5f}")
    else:
        print("未发现断点, 从头开始训练")

    epoch_bar = tqdm(range(start_epoch, cfg.EPOCHS + 1), desc="训练进度",
                     ncols=110, unit="epoch")

    for epoch in epoch_bar:
        for p_mod in model.predictors.values():
            p_mod.train()
        sum_loss = 0.0
        n_batches = 0

        batch_bar = tqdm(loader, desc=f"Epoch {epoch:03d}/{cfg.EPOCHS}",
                         ncols=110, leave=False, unit="batch")
        for x in batch_bar:
            x = x.to(device, non_blocking=True)

            pred_results = model.forward_train(x)
            total_loss, details = combined_predictor_loss(
                pred_results, lambda_cos=cfg.LAMBDA_COS)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.GRAD_CLIP)
            optimizer.step()

            sum_loss += total_loss.item()
            n_batches += 1

            detail_str = "  ".join(
                f"{k}={v['loss']:.4f}" for k, v in details.items())
            batch_bar.set_postfix_str(detail_str)

        scheduler.step()

        avg_loss = sum_loss / max(n_batches, 1)
        lr_now   = optimizer.param_groups[0]["lr"]
        epoch_bar.set_postfix(loss=f"{avg_loss:.5f}", lr=f"{lr_now:.1e}")

        line = f"Epoch {epoch:03d}/{cfg.EPOCHS} | loss={avg_loss:.5f} | lr={lr_now:.2e}"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        # 保存 checkpoint
        pred_state = model.predictors.state_dict()
        pred_state = {
            k.replace("_orig_mod.", ""): v for k, v in pred_state.items()
        }

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":      epoch,
                "predictors": pred_state,
                "loss":       avg_loss,
                "pairs":      cfg.PREDICTOR_PAIRS,
                "hook_layers": cfg.HOOK_LAYERS,
                "backbone":   cfg.BACKBONE_NAME,
            }, best_ckpt)
            tqdm.write(f"  [Epoch {epoch:03d}] best checkpoint 已保存, loss={avg_loss:.5f}")

        torch.save({
            "epoch":      epoch,
            "predictors": pred_state,
            "optimizer":  optimizer.state_dict(),
            "scheduler":  scheduler.state_dict(),
            "best_loss":  best_loss,
            "pairs":      cfg.PREDICTOR_PAIRS,
            "hook_layers": cfg.HOOK_LAYERS,
            "backbone":   cfg.BACKBONE_NAME,
        }, last_ckpt)


if __name__ == "__main__":
    train()
