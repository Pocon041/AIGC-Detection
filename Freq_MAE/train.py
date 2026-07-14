import argparse
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.EXP_DIR, exist_ok=True)
    log_path = os.path.join(cfg.EXP_DIR, "logs.txt")

    dataset = TrainDataset()
    loader  = DataLoader(
        dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )

    model = FreqMAE().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"FreqMAE 参数量: {n_params:,}")
    print(f"BLUR_SIGMA={cfg.BLUR_SIGMA}  EXP_DIR={cfg.EXP_DIR}")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.LR,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.EPOCHS, eta_min=cfg.LR * 0.01
    )

    best_loss = float("inf")
    best_ckpt = os.path.join(cfg.EXP_DIR, "best.pt")

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        sum_loss = 0.0
        n_batches = 0

        for x in tqdm(loader, desc=f"Epoch {epoch:03d}/{cfg.EPOCHS}",
                      ncols=100, leave=False):
            x = x.to(device, non_blocking=True)

            mu, log_sigma, h_gt = model(x)
            loss = gaussian_nll(mu, log_sigma, h_gt)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()

            sum_loss  += loss.item()
            n_batches += 1

        scheduler.step()

        avg_loss = sum_loss / n_batches
        lr_now   = optimizer.param_groups[0]["lr"]
        line = (
            f"Epoch {epoch:03d}/{cfg.EPOCHS} | "
            f"nll={avg_loss:.5f} | "
            f"lr={lr_now:.2e}"
        )
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch":      epoch,
                "model":      model.state_dict(),
                "loss":       avg_loss,
                "blur_sigma": cfg.BLUR_SIGMA,
            }, best_ckpt)
            print(f"  最优 checkpoint 已保存: epoch={epoch}, nll={avg_loss:.5f}")


if __name__ == "__main__":
    train()
