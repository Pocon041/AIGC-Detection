from __future__ import annotations

import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    split: str
    label: str
    generator: str
    group: str
    transform: str = "native"


def generator_name(dataset_dir: Path) -> str:
    name = dataset_dir.name.lower()
    aliases = {
        "imagenet_ai_0419_biggan": "biggan",
        "imagenet_ai_0419_vqdm": "vqdm",
        "imagenet_ai_0424_sdv5": "sdv5",
        "imagenet_ai_0424_wukong": "wukong",
        "imagenet_ai_0508_adm": "adm",
        "imagenet_glide": "glide",
        "imagenet_midjourney": "midjourney",
    }
    return aliases.get(name, name.replace("imagenet_", ""))


def image_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def _sample_disjoint(
    paths: list[Path],
    counts: Iterable[int],
    seed: int,
    window_size: int,
    stride: int,
) -> list[list[Path]]:
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    counts = tuple(counts)
    needed = sum(counts)
    eligible: list[Path] = []
    for path in shuffled:
        try:
            with Image.open(path) as image:
                width, height = image.size
            enough = (
                width >= window_size
                and height >= window_size
                and (
                    width >= window_size + stride
                    or height >= window_size + stride
                )
            )
            if enough:
                eligible.append(path)
        except OSError:
            continue
        if len(eligible) >= needed:
            break
    if len(eligible) < needed:
        raise ValueError(
            f"Only {len(eligible)} of {needed} requested images support at "
            f"least two {window_size}x{window_size} windows"
        )
    groups: list[list[Path]] = []
    cursor = 0
    for count in counts:
        groups.append(eligible[cursor: cursor + count])
        cursor += count
    return groups


def build_quick_protocol(
    root: Path,
    real_source: str,
    n_real_discovery: int,
    n_real_calibration: int,
    n_real_test: int,
    n_fake_per_generator: int,
    seed: int,
    window_size: int = 64,
    stride: int = 16,
) -> list[ImageRecord]:
    datasets = sorted(p for p in root.iterdir() if p.is_dir())
    source = next((p for p in datasets if p.name == real_source), None)
    if source is None:
        available = ", ".join(p.name for p in datasets)
        raise FileNotFoundError(
            f"Real source {real_source!r} not found. Available: {available}"
        )

    real_train = image_files(source / "train" / "nature")
    real_val = image_files(source / "val" / "nature")
    required = n_real_discovery + n_real_calibration
    if len(real_train) < required or len(real_val) < n_real_test:
        raise ValueError(
            "Not enough canonical real images for the requested disjoint split: "
            f"train={len(real_train)}, val={len(real_val)}"
        )

    discovery, calibration = _sample_disjoint(
        real_train,
        [n_real_discovery, n_real_calibration],
        seed,
        window_size,
        stride,
    )
    (test_real,) = _sample_disjoint(
        real_val,
        [n_real_test],
        seed + 1,
        window_size,
        stride,
    )

    records: list[ImageRecord] = []
    for split, paths in (
        ("discovery_real", discovery),
        ("calibration_real", calibration),
        ("test_real", test_real),
    ):
        records.extend(
            ImageRecord(
                path=p,
                split=split,
                label="real",
                generator="real",
                group=p.name.lower(),
            )
            for p in paths
        )

    for index, dataset in enumerate(datasets):
        fake_val = image_files(dataset / "val" / "ai")
        if not fake_val:
            continue
        (selected,) = _sample_disjoint(
            fake_val,
            [min(n_fake_per_generator, len(fake_val))],
            seed + 100 + index,
            window_size,
            stride,
        )
        generator = generator_name(dataset)
        records.extend(
            ImageRecord(
                path=p,
                split="test_fake",
                label="fake",
                generator=generator,
                group=f"{generator}:{p.name.lower()}",
            )
            for p in selected
        )
    return records


def add_control_records(
    records: list[ImageRecord],
    controls: Iterable[str],
    per_group: int,
) -> list[ImageRecord]:
    if per_group <= 0:
        return records
    augmented = list(records)
    test_records = [
        r for r in records if r.split in {"test_real", "test_fake"}
    ]
    by_group: dict[tuple[str, str], list[ImageRecord]] = {}
    for record in test_records:
        by_group.setdefault((record.label, record.generator), []).append(record)
    for group_records in by_group.values():
        for record in group_records[:per_group]:
            for transform in controls:
                if transform == record.transform:
                    continue
                augmented.append(
                    ImageRecord(
                        path=record.path,
                        split=record.split,
                        label=record.label,
                        generator=record.generator,
                        group=record.group,
                        transform=transform,
                    )
                )
    return augmented


def stable_seed(record: ImageRecord, seed: int) -> int:
    token = f"{record.path}|{record.transform}|{seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "little")


def _jpeg_roundtrip(image: Image.Image, quality: int = 95) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def _phase_scramble(array: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    output = np.empty_like(array, dtype=np.float32)
    for channel in range(array.shape[2]):
        spectrum = np.fft.fft2(array[:, :, channel])
        # The phase of an FFT of a real random field has Hermitian symmetry.
        # Reusing it preserves the original magnitude spectrum while ensuring
        # that the inverse remains real.
        random_spectrum = np.fft.fft2(rng.normal(size=array.shape[:2]))
        phase_unit = random_spectrum / np.maximum(
            np.abs(random_spectrum),
            1e-12,
        )
        phase_unit[0, 0] = spectrum[0, 0] / max(
            abs(spectrum[0, 0]),
            1e-12,
        )
        randomized = np.abs(spectrum) * phase_unit
        channel_out = np.fft.ifft2(randomized).real
        output[:, :, channel] = channel_out
    lo = np.percentile(output, 0.5, axis=(0, 1), keepdims=True)
    hi = np.percentile(output, 99.5, axis=(0, 1), keepdims=True)
    return np.clip((output - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)


def load_image(
    record: ImageRecord,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    with Image.open(record.path) as source:
        original_format = source.format or record.path.suffix.lstrip(".")
        original_mode = source.mode
        image = ImageOps.exif_transpose(source).convert("RGB")
        original_size = image.size

    if record.transform == "native":
        transformed = image
        array = np.asarray(transformed, dtype=np.float32) / 255.0
    elif record.transform == "jpeg95":
        transformed = _jpeg_roundtrip(image, quality=95)
        array = np.asarray(transformed, dtype=np.float32) / 255.0
    elif record.transform == "resize75":
        width, height = image.size
        size = (max(1, round(width * 0.75)), max(1, round(height * 0.75)))
        transformed = image.resize(size, resample=Image.Resampling.BICUBIC)
        array = np.asarray(transformed, dtype=np.float32) / 255.0
    elif record.transform == "phase_scramble":
        array = np.asarray(image, dtype=np.float32) / 255.0
        rng = np.random.default_rng(stable_seed(record, seed))
        array = _phase_scramble(array, rng)
        transformed = None
    else:
        raise ValueError(f"Unknown transform: {record.transform}")

    height, width = array.shape[:2]
    metadata = {
        "path": str(record.path),
        "split": record.split,
        "label": record.label,
        "generator": record.generator,
        "group": record.group,
        "transform": record.transform,
        "original_format": str(original_format).lower(),
        "original_mode": original_mode,
        "original_width": original_size[0],
        "original_height": original_size[1],
        "width": width,
        "height": height,
    }
    return array, metadata
