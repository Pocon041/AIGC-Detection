from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from run_exploratory_srn_ecg_genimage_screen import image_level_gaps, load_frozen_f_model
from run_realonly_srn_cpl_n1_dev import sha256_file


def read_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("version") != "1.0-frozen" or not protocol.get("locked"):
        raise RuntimeError("Chameleon low-D1 protocol is not frozen")
    for name, parent in protocol["parents"].items():
        candidate = Path(parent["path"])
        if not candidate.is_file() or sha256_file(candidate) != parent["sha256"]:
            raise RuntimeError(f"Chameleon low-D1 parent mismatch: {name}")
    expected = protocol["implementation"]["runner_sha256"]
    if expected == "TO_BE_FROZEN" or sha256_file(Path(__file__)) != expected:
        raise RuntimeError("Chameleon low-D1 runner hash mismatch")
    return protocol


def metadata_rows(path: Path, block: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            {"path": row["path"], "label": row["label"].lower(), "block": block}
            for row in csv.DictReader(handle)
        ]
    if len(rows) != 1024:
        raise RuntimeError(f"unexpected Chameleon {block} row count")
    if sum(row["label"] == "real" for row in rows) != 512 or sum(
        row["label"] == "fake" for row in rows
    ) != 512:
        raise RuntimeError(f"unexpected Chameleon {block} labels")
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError(f"duplicate Chameleon {block} path")
    return rows


def auc(rows: list[dict[str, Any]]) -> float:
    labels = np.asarray([row["label"] == "fake" for row in rows], dtype=np.int64)
    scores = np.asarray([row["low_D1"] for row in rows], dtype=np.float64)
    return float(roc_auc_score(labels, scores))


def main() -> None:
    protocol_path = Path("srn_ecg_chameleon_zeroshot_protocol_v1.json")
    output = Path("outputs/exploratory_srn_ecg_chameleon_zeroshot")
    protocol = read_protocol(protocol_path)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("metrics.json", "scores.csv")):
        raise RuntimeError("Chameleon low-D1 output exists; overwrite forbidden")
    lock = output / ".run.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(sha256_file(protocol_path))

    rows = []
    for block in ("a", "b"):
        rows.extend(
            metadata_rows(
                Path(protocol["parents"][f"chameleon_{block}_metadata"]["path"]), block
            )
        )
    if len({row["path"].lower() for row in rows}) != len(rows):
        raise RuntimeError("Chameleon blocks overlap by path")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_screen = json.loads(
        Path("srn_ecg_genimage_exploratory_screen_v1.json").read_text(encoding="utf-8")
    )
    model, standardizer, n1_protocol = load_frozen_f_model(parent_screen, device)
    scored = []
    for index, row in enumerate(rows, start=1):
        gaps = image_level_gaps(
            Path(row["path"]), model, standardizer, n1_protocol,
            stride=int(protocol["scoring"]["stride"]),
            batch_size=int(protocol["scoring"]["batch_size"]),
            device=device,
        )
        scored.append({**row, **gaps, "low_D1": -gaps["D1"]})
        if index % 64 == 0 or index == len(rows):
            print(f"Chameleon low-D1 {index}/{len(rows)}", flush=True)

    block_a = [row for row in scored if row["block"] == "a"]
    block_b = [row for row in scored if row["block"] == "b"]
    metrics = {
        "status": "strict_zero_target_calibration_historical_block",
        "score": "low_D1=-D1",
        "auroc": {"block_a": auc(block_a), "block_b": auc(block_b), "combined": auc(scored)},
        "access_audit": {
            "target_real_used_for_fit_or_threshold": 0,
            "target_fake_used_for_fit_or_direction": 0,
            "chameleon_images_scored": len(scored),
            "dda_coco_images": 0,
        },
    }
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "report.md").write_text(
        "# low-D1 Chameleon zero-target-calibration result\n\n"
        f"- Block A AUROC: {metrics['auroc']['block_a']:.6f}\n"
        f"- Block B AUROC: {metrics['auroc']['block_b']:.6f}\n"
        f"- Combined AUROC: {metrics['auroc']['combined']:.6f}\n\n"
        "No Chameleon image was used for score fitting, direction selection, or threshold calibration.\n",
        encoding="utf-8",
    )
    lock.unlink()
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
