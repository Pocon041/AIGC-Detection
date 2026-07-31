from __future__ import annotations

import csv
import hashlib
import json
import ntpath
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

from run_exploratory_srn_ecg_genimage_screen import (
    image_level_gaps,
    load_frozen_f_model,
    read_protocol as _unused_read_protocol,
)
from run_realonly_srn_cpl_n1_dev import sha256_file


GENERATOR_DIRS = {
    "vqdm": Path(r"D:\Genimage-Tiny\imagenet_ai_0419_vqdm\val\ai"),
    "sdv5": Path(r"D:\Genimage-Tiny\imagenet_ai_0424_sdv5\val\ai"),
    "wukong": Path(r"D:\Genimage-Tiny\imagenet_ai_0424_wukong\val\ai"),
    "adm": Path(r"D:\Genimage-Tiny\imagenet_ai_0508_adm\val\ai"),
    "glide": Path(r"D:\Genimage-Tiny\imagenet_glide\val\ai"),
    "midjourney": Path(r"D:\Genimage-Tiny\imagenet_midjourney\val\ai"),
}
REAL_DIR = Path(r"D:\Genimage-Tiny\imagenet_ai_0419_biggan\val\nature")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def normalized_path(path: Path | str) -> str:
    return ntpath.normcase(ntpath.normpath(str(path).replace("/", "\\")))


def selection_key(seed: str, group: str, path: Path) -> str:
    payload = f"{seed}\0{group}\0{normalized_path(path)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("independent ECG protocol is not frozen")
    if protocol.get("status") != "exploratory_independent_confirmation":
        raise RuntimeError("unexpected independent ECG status")
    for name, parent in protocol["parents"].items():
        candidate = Path(parent["path"])
        if not candidate.is_file() or sha256_file(candidate) != parent["sha256"]:
            raise RuntimeError(f"independent ECG parent mismatch: {name}")
    expected = protocol["implementation"]["runner_sha256"]
    if expected == "TO_BE_FROZEN" or sha256_file(Path(__file__)) != expected:
        raise RuntimeError("independent ECG runner hash mismatch")
    return protocol


def historical_paths(protocol: dict[str, Any]) -> set[str]:
    path = Path(protocol["parents"]["screen_metadata"]["path"])
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {normalized_path(row["path"]) for row in csv.DictReader(handle)}


def select_group(
    directory: Path,
    group: str,
    *,
    excluded: set[str],
    seed: str,
    count: int,
) -> list[Path]:
    if not directory.is_dir():
        raise RuntimeError(f"missing independent ECG directory: {directory}")
    candidates = []
    for path in directory.iterdir():
        if (
            not path.is_file()
            or path.suffix.lower() not in EXTENSIONS
            or normalized_path(path) in excluded
        ):
            continue
        try:
            with Image.open(path) as image:
                transposed = ImageOps.exif_transpose(image)
                width, height = transposed.size
        except (OSError, ValueError):
            continue
        if width >= 256 and height >= 256:
            candidates.append(path)
    candidates.sort(key=lambda path: (selection_key(seed, group, path), normalized_path(path)))
    if len(candidates) < count:
        raise RuntimeError(f"insufficient independent ECG images for {group}")
    return candidates[:count]


def build_holdout(protocol: dict[str, Any]) -> list[dict[str, str]]:
    excluded = historical_paths(protocol)
    seed = str(protocol["selection"]["seed"])
    count = int(protocol["selection"]["images_per_group"])
    rows = [
        {"path": str(path), "label": "real", "generator": "real"}
        for path in select_group(REAL_DIR, "real", excluded=excluded, seed=seed, count=count)
    ]
    for generator, directory in GENERATOR_DIRS.items():
        rows.extend(
            {"path": str(path), "label": "fake", "generator": generator}
            for path in select_group(
                directory, generator, excluded=excluded, seed=seed, count=count
            )
        )
    if len({normalized_path(row["path"]) for row in rows}) != len(rows):
        raise RuntimeError("independent ECG selection contains duplicate paths")
    expected = Counter({("real", "real"): count})
    expected.update({("fake", generator): count for generator in GENERATOR_DIRS})
    if Counter((row["label"], row["generator"]) for row in rows) != expected:
        raise RuntimeError("independent ECG selection composition mismatch")
    return rows


def signed_scores(statistics: dict[str, float]) -> dict[str, float]:
    return {
        "low_D1": -statistics["D1"],
        "low_D2": -statistics["D2"],
        "low_D3": -statistics["D3"],
        "low_G12": -statistics["G12"],
        "low_G1C": -statistics["G1C"],
        "low_G23": -statistics["G23"],
    }


def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    score_names = ("low_D1", "low_D2", "low_D3", "low_G12", "low_G1C", "low_G23")
    real = [row for row in rows if row["label"] == "real"]
    results = {}
    for name in score_names:
        per_generator = {}
        for generator in GENERATOR_DIRS:
            subset = real + [row for row in rows if row["generator"] == generator]
            labels = np.asarray([row["label"] == "fake" for row in subset])
            scores = np.asarray([row[name] for row in subset], dtype=np.float64)
            per_generator[generator] = float(roc_auc_score(labels, scores))
        results[name] = {
            "per_generator": per_generator,
            "macro_auroc": float(np.mean(list(per_generator.values()))),
            "minimum_generator_auroc": float(min(per_generator.values())),
        }
    return results


def main() -> None:
    protocol_path = Path("srn_ecg_independent_holdout_protocol_v1.json")
    output = Path("outputs/exploratory_srn_ecg_independent_holdout")
    protocol = read_protocol(protocol_path)
    rows = build_holdout(protocol)
    output.mkdir(parents=True, exist_ok=True)
    protected = (output / "metrics.json", output / "scores.csv")
    if any(path.exists() for path in protected):
        raise RuntimeError("independent ECG output exists; overwrite forbidden")
    lock = output / ".run.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(sha256_file(protocol_path))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Reuse the checkpoint loading contract from the frozen first screen.
    parent_protocol = json.loads(
        Path("srn_ecg_genimage_exploratory_screen_v1.json").read_text(encoding="utf-8")
    )
    model, standardizer, n1_protocol = load_frozen_f_model(parent_protocol, device)
    scored = []
    for index, row in enumerate(rows, start=1):
        statistics = image_level_gaps(
            Path(row["path"]), model, standardizer, n1_protocol,
            stride=int(protocol["scoring"]["stride"]),
            batch_size=int(protocol["scoring"]["batch_size"]),
            device=device,
        )
        scored.append({**row, **statistics, **signed_scores(statistics)})
        if index % 32 == 0 or index == len(rows):
            print(f"independent ECG {index}/{len(rows)}", flush=True)

    results = evaluate(scored)
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    metrics = {
        "status": protocol["status"],
        "primary": "low_D1",
        "results": results,
        "selection": {
            "seed": protocol["selection"]["seed"],
            "rows": len(rows),
            "historical_paths_excluded": len(historical_paths(protocol)),
        },
        "access_audit": {
            "new_real_images": sum(row["label"] == "real" for row in rows),
            "new_fake_images": sum(row["label"] == "fake" for row in rows),
            "chameleon_images": 0,
            "dda_coco_images": 0,
        },
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Independent within-GenImage ECG confirmation",
        "",
        "The primary low_D1 direction was frozen after the earlier exploratory screen.",
        "All images here are path-disjoint from the earlier screen.",
        "",
        "| Score | Macro AUROC | Minimum generator AUROC |",
        "|---|---:|---:|",
    ]
    for name, item in results.items():
        lines.append(f"| {name} | {item['macro_auroc']:.6f} | {item['minimum_generator_auroc']:.6f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lock.unlink()
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
