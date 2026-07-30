from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import CenterCrop, Compose, Normalize, ToTensor

from cyclo_pilot.codec_match import common_jpeg_rgb
from cyclo_pilot.csd import protocol_from_json, sha256
from train_codec_robust_resnet import (
    CodecPairDataset,
    freeze_shallow_and_bn,
    keep_bn_eval,
    symmetric_kl,
    worker_init,
)


SOURCES = {
    "biggan": "imagenet_ai_0419_biggan",
    "vqdm": "imagenet_ai_0419_vqdm",
    "sdv5": "imagenet_ai_0424_sdv5",
    "wukong": "imagenet_ai_0424_wukong",
    "adm": "imagenet_ai_0508_adm",
    "glide": "imagenet_glide",
    "midjourney": "imagenet_midjourney",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Progressively expand the codec-controlled visual expert "
            "to the full eligible GenImage-Tiny training split."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("strict_zs_full_v1_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/strict_zs_full_v1"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--stop-after",
        choices=("25", "50", "100"),
        default="100",
        help="Stop after this registered stage; completed stages resume.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Freeze and audit manifests without training.",
    )
    return parser.parse_args()


def order_key(path: Path, seed: int, group: str) -> str:
    return hashlib.sha256(
        f"{seed}|{group}|{str(path).lower()}".encode("utf-8")
    ).hexdigest()


def image_is_eligible(path: Path, minimum: int) -> bool:
    try:
        with Image.open(path) as image:
            width, height = image.size
        return width >= minimum and height >= minimum
    except (OSError, ValueError):
        return False


def candidate_rows(
    root: Path,
    split: str,
    fake_generators: list[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for generator, directory in SOURCES.items():
        real_root = root / directory / split / "nature"
        rows.extend(
            {
                "path": str(path),
                "label": 0,
                "group": f"real:{generator}",
                "generator": generator,
                "split": split,
            }
            for path in real_root.iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if generator not in fake_generators:
            continue
        fake_root = root / directory / split / "ai"
        rows.extend(
            {
                "path": str(path),
                "label": 1,
                "group": f"fake:{generator}",
                "generator": generator,
                "split": split,
            }
            for path in fake_root.iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
        )
    return rows


def eligible_rows(
    rows: list[dict[str, object]],
    minimum: int,
    workers: int = 32,
) -> list[dict[str, object]]:
    paths = [Path(str(row["path"])) for row in rows]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        keep = list(
            pool.map(
                lambda path: image_is_eligible(path, minimum),
                paths,
            )
        )
    return [row for row, valid in zip(rows, keep) if valid]


def prepare_rows(
    root: Path,
    split: str,
    fake_generators: list[str],
    minimum: int,
    seed: int,
) -> list[dict[str, object]]:
    rows = eligible_rows(
        candidate_rows(root, split, fake_generators), minimum
    )
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["group"])].append(row)
    ordered: list[dict[str, object]] = []
    for group in sorted(grouped):
        values = sorted(
            grouped[group],
            key=lambda row: order_key(
                Path(str(row["path"])), seed, group
            ),
        )
        for rank, row in enumerate(values):
            ordered.append(
                {
                    **row,
                    "rank_in_group": rank,
                    "group_count": len(values),
                }
            )
    return ordered


def stage_rows(
    full_rows: list[dict[str, object]], fraction: float
) -> list[dict[str, object]]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Stage fraction must be in (0, 1]")
    output = []
    for row in full_rows:
        count = int(row["group_count"])
        selected = count if fraction == 1.0 else math.floor(
            count * fraction
        )
        if int(row["rank_in_group"]) < max(1, selected):
            output.append(row)
    return output


def group_counts(
    rows: list[dict[str, object]]
) -> dict[str, int]:
    return dict(sorted(Counter(str(row["group"]) for row in rows).items()))


def verify_counts(
    rows: list[dict[str, object]],
    expected: dict[str, object],
    split: str,
) -> None:
    real = sum(int(row["label"]) == 0 for row in rows)
    fake = sum(int(row["label"]) == 1 for row in rows)
    wanted = expected[split]
    if real != int(wanted["real"]) or fake != int(wanted["fake"]):
        raise RuntimeError(
            f"{split} count changed: real={real}, fake={fake}; "
            f"expected {wanted}"
        )


def assert_no_target_paths(
    rows: list[dict[str, object]], target_token: str
) -> None:
    token = target_token.lower()
    leaked = [
        str(row["path"])
        for row in rows
        if token in str(row["path"]).lower()
    ]
    if leaked:
        raise RuntimeError(
            f"Target-source path entered training/calibration: {leaked[0]}"
        )


def make_manifest(
    protocol: dict[str, object], protocol_path: Path
) -> dict[str, object]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    fake_generators = [
        str(value) for value in data["fake_generators"]
    ]
    minimum = int(data["minimum_dimension"])
    seed = int(protocol["seed"])
    train = prepare_rows(
        root, "train", fake_generators, minimum, seed
    )
    validation = prepare_rows(
        root, "val", fake_generators, minimum, seed + 1
    )
    verify_counts(train, data["expected_eligible_counts"], "train")
    verify_counts(
        validation, data["expected_eligible_counts"], "validation"
    )
    target_token = str(protocol["target_isolation"]["path_token"])
    assert_no_target_paths(train + validation, target_token)
    stages = {}
    previous: set[str] = set()
    for stage in protocol["training"]["stages"]:
        name = str(stage["name"])
        rows = stage_rows(train, float(stage["fraction"]))
        paths = {str(row["path"]).lower() for row in rows}
        if not previous.issubset(paths):
            raise RuntimeError("Progressive stage manifests are not nested")
        previous = paths
        stages[name] = {
            "fraction": float(stage["fraction"]),
            "count": len(rows),
            "group_counts": group_counts(rows),
        }
    return {
        "selection_before_training": True,
        "protocol_sha256": sha256(protocol_path),
        "seed": seed,
        "minimum_dimension": minimum,
        "train_rows": train,
        "validation_rows": validation,
        "stages": stages,
        "target_source_paths_read": 0,
    }


def load_model(
    checkpoint: Path, device: torch.device
) -> nn.Sequential:
    backbone = timm.create_model(
        "resnet50.a1_in1k", pretrained=False, num_classes=0
    )
    model = nn.Sequential(
        backbone, nn.Linear(backbone.num_features, 2)
    ).to(device)
    payload = torch.load(
        checkpoint, map_location=device, weights_only=False
    )
    model.load_state_dict(payload["state_dict"])
    return model


class Q75Dataset(Dataset):
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.transform = Compose(
            [
                CenterCrop(224),
                ToTensor(),
                Normalize(MEAN, STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = common_jpeg_rgb(
            Path(self.paths[index]), 256, 75, 2
        )
        return self.transform(image)


def score_paths(
    model: nn.Module,
    paths: list[str],
    device: torch.device,
    workers: int,
) -> np.ndarray:
    loader = DataLoader(
        Q75Dataset(paths),
        batch_size=128,
        shuffle=False,
        num_workers=max(0, workers),
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    values = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            probabilities = torch.softmax(
                model(batch.to(device, non_blocking=True)), dim=1
            )[:, 1]
            values.extend(probabilities.cpu().numpy().tolist())
    return np.asarray(values, dtype=np.float64)


def evaluate_genimage(
    model: nn.Module,
    rows: list[dict[str, object]],
    device: torch.device,
    workers: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = pd.DataFrame(rows)
    frame["score"] = score_paths(
        model, frame["path"].astype(str).tolist(), device, workers
    )
    labels = frame["label"].to_numpy(np.int64)
    pooled = float(roc_auc_score(labels, frame["score"]))
    by_generator = {}
    for generator in sorted(
        set(frame[frame["label"] == 1]["generator"])
    ):
        pair = frame[
            (frame["generator"] == generator)
            & frame["label"].isin((0, 1))
        ]
        by_generator[str(generator)] = float(
            roc_auc_score(pair["label"], pair["score"])
        )
    values = np.asarray(list(by_generator.values()), dtype=np.float64)
    return frame, {
        "pooled_auroc": pooled,
        "macro_auroc": float(values.mean()),
        "minimum_generator_auroc": float(values.min()),
        "by_generator_auroc": by_generator,
        "real_count": int((frame["label"] == 0).sum()),
        "fake_count": int((frame["label"] == 1).sum()),
        "checkpoint_selection_use": False,
    }


def calibration_rows(
    protocol: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    calibration = protocol["threshold_calibration"]
    source = pd.read_csv(Path(str(calibration["source_manifest"])))
    allowed = {str(value) for value in calibration["allowed_sources"]}
    source = source[source["source"].astype(str).isin(allowed)].copy()
    fit = source[source["role"] == "threshold_calibration"].copy()
    gate = source[source["role"] == "heldout_gate"].copy()
    if set(fit["source"].astype(str)) != allowed:
        raise RuntimeError("A registered calibration source is missing")
    if set(gate["source"].astype(str)) != allowed:
        raise RuntimeError("A registered heldout source is missing")
    token = str(protocol["target_isolation"]["path_token"])
    records = pd.concat((fit, gate), ignore_index=True).to_dict("records")
    assert_no_target_paths(records, token)
    return fit[["path", "source", "role"]], gate[
        ["path", "source", "role"]
    ]


def evaluate_threshold(
    model: nn.Module,
    protocol: dict[str, object],
    device: torch.device,
    workers: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    fit, gate = calibration_rows(protocol)
    fit["score"] = score_paths(
        model, fit["path"].astype(str).tolist(), device, workers
    )
    gate["score"] = score_paths(
        model, gate["path"].astype(str).tolist(), device, workers
    )
    source_thresholds = {
        str(source): float(
            np.quantile(group["score"], 0.95, method="higher")
        )
        for source, group in fit.groupby("source")
    }
    threshold = max(source_thresholds.values())
    fpr_by_source = {
        str(source): float(np.mean(group["score"] > threshold))
        for source, group in gate.groupby("source")
    }
    combined = pd.concat((fit, gate), ignore_index=True)
    return combined, {
        "threshold": threshold,
        "source_thresholds": source_thresholds,
        "heldout_overall_fpr": float(
            np.mean(gate["score"] > threshold)
        ),
        "heldout_fpr_by_source": fpr_by_source,
        "target_source_real_used": 0,
    }


def train_one_stage(
    model: nn.Sequential,
    rows: list[dict[str, object]],
    stage: dict[str, object],
    protocol: dict[str, object],
    device: torch.device,
    workers: int,
    stage_seed: int,
) -> dict[str, float]:
    freeze_shallow_and_bn(model)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    parameter
                    for parameter in model[0].parameters()
                    if parameter.requires_grad
                ],
                "lr": float(stage["backbone_lr"]),
            },
            {
                "params": model[1].parameters(),
                "lr": float(stage["head_lr"]),
            },
        ],
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    dataset = CodecPairDataset(rows, stage_seed)
    generator = torch.Generator()
    generator.manual_seed(stage_seed)
    loader = DataLoader(
        dataset,
        batch_size=int(protocol["training"]["batch_size"]),
        shuffle=True,
        num_workers=max(0, workers),
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=worker_init,
        generator=generator,
    )
    consistency_weight = float(
        protocol["training"]["consistency_weight"]
    )
    epochs = int(stage["epochs"])
    aggregate: list[dict[str, float]] = []
    for epoch in range(epochs):
        model.train()
        keep_bn_eval(model)
        totals = {
            "loss": 0.0,
            "classification_loss": 0.0,
            "consistency_loss": 0.0,
            "correct": 0.0,
            "count": 0.0,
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
            consistency = symmetric_kl(fixed_logit, random_logit)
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
            totals["correct"] += float(
                (fixed_logit.argmax(dim=1) == label).sum()
            )
            totals["count"] += batch
        result = {
            "epoch": float(epoch + 1),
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
        aggregate.append(result)
        print(
            json.dumps(
                {"stage": stage["name"], **result}
            ),
            flush=True,
        )
    return aggregate[-1]


def save_checkpoint(
    path: Path,
    model: nn.Module,
    protocol_path: Path,
    manifest_path: Path,
    stage_name: str,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "stage": stage_name,
            "protocol_sha256": sha256(protocol_path),
            "manifest_sha256": sha256(manifest_path),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Strict zero-shot full-data protocol is not locked")
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("r0_protocol", "r0_protocol_sha256"),
        ("r0_checkpoint", "r0_checkpoint_sha256"),
        ("r0_train_manifest", "r0_train_manifest_sha256"),
        ("training_code", "training_code_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")
    parent_manifest = json.loads(
        Path(str(parent["r0_train_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    assert_no_target_paths(
        parent_manifest["rows"],
        str(protocol["target_isolation"]["path_token"]),
    )

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if manifest["protocol_sha256"] != sha256(args.protocol):
            raise RuntimeError("Existing manifest/protocol mismatch")
    else:
        manifest = make_manifest(protocol, args.protocol)
        manifest_path.write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    if args.manifest_only:
        print(
            json.dumps(
                {
                    "manifest_sha256": sha256(manifest_path),
                    "stages": manifest["stages"],
                },
                indent=2,
            )
        )
        return

    seed = int(protocol["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics_path = args.output / "training_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        completed = [str(value) for value in metrics["completed_stages"]]
    else:
        metrics = {
            "protocol_sha256": sha256(args.protocol),
            "manifest_sha256": sha256(manifest_path),
            "device": str(device),
            "target_source_samples_read": 0,
            "chameleon_used_for_training_or_threshold": False,
            "checkpoint_selection_from_validation": False,
            "completed_stages": [],
            "stages": [],
        }
        completed = []

    registered_stages = [
        dict(stage) for stage in protocol["training"]["stages"]
    ]
    names = [str(stage["name"]) for stage in registered_stages]
    stop_index = names.index(args.stop_after)
    if completed:
        checkpoint = args.output / f"stage_{completed[-1]}.pt"
    else:
        checkpoint = Path(str(parent["r0_checkpoint"]))
    model = load_model(checkpoint, device)

    started = time.perf_counter()
    for index, stage in enumerate(registered_stages):
        name = str(stage["name"])
        if index > stop_index:
            break
        if name in completed:
            continue
        rows = stage_rows(
            manifest["train_rows"], float(stage["fraction"])
        )
        stage_started = time.perf_counter()
        training = train_one_stage(
            model,
            rows,
            stage,
            protocol,
            device,
            args.workers,
            seed + 1000 * (index + 1),
        )
        checkpoint_path = args.output / f"stage_{name}.pt"
        save_checkpoint(
            checkpoint_path,
            model,
            args.protocol,
            manifest_path,
            name,
        )
        validation_scores, validation = evaluate_genimage(
            model,
            manifest["validation_rows"],
            device,
            args.workers,
        )
        calibration_scores, threshold = evaluate_threshold(
            model, protocol, device, args.workers
        )
        validation_path = args.output / f"stage_{name}_genimage.csv"
        calibration_path = (
            args.output / f"stage_{name}_real_calibration.csv"
        )
        validation_scores.to_csv(validation_path, index=False)
        calibration_scores.to_csv(calibration_path, index=False)
        stage_metrics = {
            "name": name,
            "fraction": float(stage["fraction"]),
            "train_count": len(rows),
            "group_counts": group_counts(rows),
            "training": training,
            "genimage_validation": validation,
            "source_only_threshold": threshold,
            "runtime_seconds": time.perf_counter() - stage_started,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "genimage_scores_sha256": sha256(validation_path),
            "calibration_scores_sha256": sha256(calibration_path),
        }
        metrics["completed_stages"].append(name)
        metrics["stages"].append(stage_metrics)
        metrics["runtime_seconds_latest_invocation"] = (
            time.perf_counter() - started
        )
        metrics_path.write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(json.dumps(stage_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
