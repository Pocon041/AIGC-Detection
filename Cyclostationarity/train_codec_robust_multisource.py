from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from cyclo_pilot.csd import protocol_from_json, sha256
from train_codec_robust_resnet import (
    CodecPairDataset,
    freeze_shallow_and_bn,
    keep_bn_eval,
    symmetric_kl,
    worker_init,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train codec-robust multi-source visual expert R1."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("codec_robust_multisource_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/codec_robust_multisource"),
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def order_key(path: str, seed: int) -> str:
    return hashlib.sha256(
        f"{seed}|{path.lower()}".encode("utf-8")
    ).hexdigest()


def make_rows(
    protocol: dict[str, object]
) -> list[dict[str, object]]:
    parent = protocol["parent"]
    base_manifest = json.loads(
        Path(str(parent["r0_train_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    rows = []
    for row in base_manifest["rows"]:
        label = int(row["label"])
        rows.append(
            {
                **row,
                "group": "gen_fake" if label else "gen_real",
            }
        )
    web = pd.read_csv(Path(str(parent["old_web_scores"])))
    seed = int(protocol["seed"])
    count = int(protocol["data"]["web_count_per_label"])
    for label in ("real", "fake"):
        group = web[web["label"] == label].copy()
        group["_order"] = group["path"].astype(str).map(
            lambda path: order_key(path, seed)
        )
        group = group.sort_values("_order").iloc[:count]
        rows.extend(
            {
                "path": str(path),
                "label": 0 if label == "real" else 1,
                "generator": f"web_{label}",
                "group": f"web_{label}",
            }
            for path in group["path"]
        )
    return rows


def load_r0(
    path: Path, device: torch.device
) -> torch.nn.Sequential:
    backbone = timm.create_model(
        "resnet50.a1_in1k", pretrained=False, num_classes=0
    )
    model = torch.nn.Sequential(
        backbone, torch.nn.Linear(backbone.num_features, 2)
    ).to(device)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    return model


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("R1 protocol is not locked")
    parent = protocol["parent"]
    pairs = (
        ("r0_protocol", "r0_protocol_sha256"),
        ("r0_checkpoint", "r0_checkpoint_sha256"),
        ("r0_train_manifest", "r0_train_manifest_sha256"),
        ("old_web_scores", "old_web_scores_sha256"),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = make_rows(protocol)
    manifest_path = args.output / "train_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "selection_before_training": True,
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    seed = int(protocol["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_r0(Path(str(parent["r0_checkpoint"])), device)
    freeze_shallow_and_bn(model)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    parameter
                    for parameter in model[0].parameters()
                    if parameter.requires_grad
                ],
                "lr": float(protocol["training"]["backbone_lr"]),
            },
            {
                "params": model[1].parameters(),
                "lr": float(protocol["training"]["head_lr"]),
            },
        ],
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    dataset = CodecPairDataset(rows, seed)
    counts = Counter(str(row["group"]) for row in rows)
    sample_weights = torch.tensor(
        [1.0 / counts[str(row["group"])] for row in rows],
        dtype=torch.double,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(rows),
        replacement=True,
        generator=generator,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(protocol["training"]["batch_size"]),
        sampler=sampler,
        num_workers=max(0, args.workers),
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=worker_init,
        generator=generator,
    )
    consistency_weight = float(
        protocol["training"]["consistency_weight"]
    )
    history = []
    started = time.perf_counter()
    for epoch in range(int(protocol["training"]["epochs"])):
        model.train()
        keep_bn_eval(model)
        totals = {
            "loss": 0.0,
            "classification_loss": 0.0,
            "consistency_loss": 0.0,
            "correct": 0,
            "count": 0,
        }
        for fixed, random_view, label in loader:
            fixed = fixed.to(device, non_blocking=True)
            random_view = random_view.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            fixed_logit = model(fixed)
            random_logit = model(random_view)
            classification = 0.5 * (
                F.cross_entropy(fixed_logit, label)
                + F.cross_entropy(random_logit, label)
            )
            consistency = symmetric_kl(
                fixed_logit, random_logit
            )
            loss = classification + consistency_weight * consistency
            loss.backward()
            optimizer.step()
            batch = len(label)
            totals["loss"] += float(loss.detach()) * batch
            totals["classification_loss"] += (
                float(classification.detach()) * batch
            )
            totals["consistency_loss"] += (
                float(consistency.detach()) * batch
            )
            totals["correct"] += int(
                (fixed_logit.argmax(dim=1) == label).sum()
            )
            totals["count"] += batch
        result = {
            "epoch": epoch + 1,
            "loss": totals["loss"] / totals["count"],
            "classification_loss": (
                totals["classification_loss"] / totals["count"]
            ),
            "consistency_loss": (
                totals["consistency_loss"] / totals["count"]
            ),
            "fixed_q75_accuracy": (
                totals["correct"] / totals["count"]
            ),
        }
        history.append(result)
        print(json.dumps(result), flush=True)
    checkpoint_path = args.output / "codec_robust_multisource.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "protocol_sha256": sha256(args.protocol),
            "manifest_sha256": sha256(manifest_path),
        },
        checkpoint_path,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "group_counts": dict(counts),
        "sampling": "equal expected probability across four groups",
        "history": history,
        "validation_images_read": 0,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(manifest_path),
        "checkpoint_sha256": sha256(checkpoint_path),
    }
    args.output.joinpath("training_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
