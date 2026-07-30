from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    ToTensor,
)
from torchvision.transforms import InterpolationMode

from cyclo_pilot.codec_match import common_jpeg_rgb
from cyclo_pilot.csd import protocol_from_json, sha256


GENERATORS = {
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
        description="Fine-tune a codec-robust GenImage visual expert."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("codec_robust_resnet_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/codec_robust_resnet"),
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def hashed_order(paths: list[Path], seed: int) -> list[Path]:
    return sorted(
        paths,
        key=lambda path: hashlib.sha256(
            f"{seed}|{str(path).lower()}".encode("utf-8")
        ).hexdigest(),
    )


def eligible_resolution(path: Path, minimum: int = 256) -> bool:
    with Image.open(path) as image:
        width, height = image.size
    return width >= minimum and height >= minimum


def make_manifest(protocol: dict[str, object]) -> list[dict[str, object]]:
    data = protocol["data"]
    root = Path(str(data["root"]))
    seed = int(protocol["seed"])
    real_root = (
        root
        / GENERATORS["biggan"]
        / "train"
        / "nature"
    )
    real_paths = [
        path
        for path in real_root.iterdir()
        if path.suffix.lower() in IMAGE_SUFFIXES
        and eligible_resolution(path)
    ]
    real_paths = hashed_order(real_paths, seed)[
        : int(data["real_count"])
    ]
    rows = [
        {
            "path": str(path),
            "label": 0,
            "generator": "real",
        }
        for path in real_paths
    ]
    per_generator = int(data["fake_count_per_generator"])
    fake_generators = [
        str(value) for value in data["fake_generators"]
    ]
    for offset, generator in enumerate(fake_generators):
        directory = GENERATORS[generator]
        fake_root = root / directory / "train" / "ai"
        paths = [
            path
            for path in fake_root.iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
            and eligible_resolution(path)
        ]
        selected = hashed_order(paths, seed + 100 + offset)[
            :per_generator
        ]
        rows.extend(
            {
                "path": str(path),
                "label": 1,
                "generator": generator,
            }
            for path in selected
        )
    expected = (
        int(data["real_count"])
        + per_generator * len(fake_generators)
    )
    if len(rows) != expected:
        raise RuntimeError(f"Manifest count {len(rows)} != {expected}")
    return rows


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=int(quality),
        subsampling=2,
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


class CodecPairDataset(Dataset):
    def __init__(
        self, rows: list[dict[str, object]], seed: int
    ) -> None:
        self.rows = rows
        self.seed = seed
        self.random_crop = RandomResizedCrop(
            256,
            scale=(0.55, 1.0),
            ratio=(0.85, 1.18),
            interpolation=InterpolationMode.BICUBIC,
        )
        self.horizontal_flip = RandomHorizontalFlip()
        self.final = Compose(
            [
                CenterCrop(224),
                ToTensor(),
                Normalize(MEAN, STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _random_view(self, path: Path) -> Image.Image:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image = self.horizontal_flip(self.random_crop(image))
        scale = random.choice((0.5, 0.625, 0.75, 1.0))
        if scale < 1.0:
            size = max(32, int(round(256 * scale)))
            interpolation = random.choice(
                (Image.Resampling.BILINEAR, Image.Resampling.BICUBIC)
            )
            image = image.resize(
                (size, size), resample=interpolation
            ).resize((256, 256), resample=interpolation)
        quality = random.choice((50, 60, 75, 85, 95))
        return jpeg_roundtrip(image, quality)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        row = self.rows[index]
        path = Path(str(row["path"]))
        fixed = common_jpeg_rgb(path, 256, 75, 2)
        random_view = self._random_view(path)
        return (
            self.final(fixed),
            self.final(random_view),
            int(row["label"]),
        )


def load_model(
    checkpoint_path: Path, device: torch.device
) -> nn.Sequential:
    backbone = timm.create_model(
        "resnet50.a1_in1k", pretrained=False, num_classes=0
    )
    model = nn.Sequential(
        backbone, nn.Linear(backbone.num_features, 2)
    ).to(device)
    state = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    translated = {
        (
            "0." + key[9:]
            if key.startswith("backbone.")
            else "1." + key[5:]
            if key.startswith("head.")
            else key
        ): value
        for key, value in state.items()
    }
    model.load_state_dict(translated)
    return model


def freeze_shallow_and_bn(model: nn.Sequential) -> None:
    backbone = model[0]
    for name, parameter in backbone.named_parameters():
        if name.startswith(
            ("conv1", "bn1", "act1", "maxpool", "layer1")
        ):
            parameter.requires_grad = False
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False


def keep_bn_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def symmetric_kl(
    first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    first_log = F.log_softmax(first, dim=1)
    second_log = F.log_softmax(second, dim=1)
    first_p = first_log.exp()
    second_p = second_log.exp()
    return 0.5 * (
        F.kl_div(first_log, second_p, reduction="batchmean")
        + F.kl_div(second_log, first_p, reduction="batchmean")
    )


def worker_init(worker_id: int) -> None:
    seed = int(torch.initial_seed() % (2**32))
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Codec-robust protocol is not locked")
    parent = protocol["parent"]
    checkpoint = Path(str(parent["checkpoint"]))
    if sha256(checkpoint).lower() != str(
        parent["checkpoint_sha256"]
    ).lower():
        raise RuntimeError("Initialization checkpoint changed")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = make_manifest(protocol)
    manifest_path = args.output / "train_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "selection_before_training": True,
                "seed": int(protocol["seed"]),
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
    model = load_model(checkpoint, device)
    freeze_shallow_and_bn(model)
    backbone_parameters = [
        parameter
        for parameter in model[0].parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_parameters,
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
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=int(protocol["training"]["batch_size"]),
        shuffle=True,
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
        total_loss = 0.0
        total_ce = 0.0
        total_consistency = 0.0
        total = 0
        correct = 0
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
            total += batch
            total_loss += float(loss.detach()) * batch
            total_ce += float(classification.detach()) * batch
            total_consistency += float(consistency.detach()) * batch
            correct += int(
                (fixed_logit.argmax(dim=1) == label).sum()
            )
        epoch_metrics = {
            "epoch": epoch + 1,
            "loss": total_loss / total,
            "classification_loss": total_ce / total,
            "consistency_loss": total_consistency / total,
            "fixed_q75_accuracy": correct / total,
        }
        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics), flush=True)

    checkpoint_path = args.output / "codec_robust_resnet.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "timm resnet50.a1_in1k + linear-2",
            "protocol_sha256": sha256(args.protocol),
            "manifest_sha256": sha256(manifest_path),
        },
        checkpoint_path,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "history": history,
        "fixed_epochs_no_early_stopping": True,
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
