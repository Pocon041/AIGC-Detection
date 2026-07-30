from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import CenterCrop, Compose, Normalize, ToTensor

from cyclo_pilot.codec_match import common_jpeg_rgb
from cyclo_pilot.csd import protocol_from_json, sha256
from run_operator_bank_v1 import score_d2b_real


class Q75Dataset(Dataset):
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.transform = Compose(
            [
                CenterCrop(224),
                ToTensor(),
                Normalize(
                    (0.485, 0.456, 0.406),
                    (0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = common_jpeg_rgb(
            Path(self.paths[index]), 256, 75, 2
        )
        return self.transform(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen hybrid R0-D2b confirmation."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("hybrid_r0d_confirmation_protocol.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "outputs/hybrid_r0d_confirmation/manifest.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hybrid_r0d_confirmation"),
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parent"]
    pairs = (
        ("r0_protocol", "r0_protocol_sha256"),
        ("r0_checkpoint", "r0_checkpoint_sha256"),
        ("r0_training_metrics", "r0_training_metrics_sha256"),
        ("r0_development_metrics", "r0_development_metrics_sha256"),
        ("r0_registered_real_scores", "r0_registered_real_scores_sha256"),
        ("r0_old_chameleon_scores", "r0_old_chameleon_scores_sha256"),
        ("bank_v1_protocol", "bank_v1_protocol_sha256"),
        (
            "expert_calibration_paths_and_d2b",
            "expert_calibration_paths_and_d2b_sha256",
        ),
        (
            "fusion_calibration_paths_and_d2b",
            "fusion_calibration_paths_and_d2b_sha256",
        ),
        ("codec_code", "codec_code_sha256"),
        (
            "prior_exclusion_registry",
            "prior_exclusion_registry_sha256",
        ),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent changed: {path}")


def load_r0(
    path: Path, device: torch.device
) -> torch.nn.Sequential:
    backbone = timm.create_model(
        "resnet50.a1_in1k", pretrained=False, num_classes=0
    )
    model = torch.nn.Sequential(
        backbone, torch.nn.Linear(backbone.num_features, 2)
    ).to(device)
    payload = torch.load(
        path, map_location=device, weights_only=False
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def score_r0(
    model: torch.nn.Module,
    paths: list[str],
    device: torch.device,
) -> np.ndarray:
    output = []
    loader = DataLoader(
        Q75Dataset(paths),
        batch_size=128,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    with torch.no_grad():
        for values in loader:
            probability = torch.softmax(
                model(values.to(device, non_blocking=True)), dim=1
            )[:, 1]
            output.extend(probability.cpu().numpy().tolist())
    return np.asarray(output, dtype=np.float64)


def record_frame(
    manifest: dict[str, object],
) -> pd.DataFrame:
    rows = []
    for label, key in (
        ("real", "real_test"),
        ("fake", "fake_test"),
    ):
        for row in manifest[key]:
            path = Path(str(row["path"]))
            if sha256(path).lower() != str(row["sha256"]).lower():
                raise RuntimeError(f"Confirmation image changed: {path}")
            rows.append(
                {
                    "path": str(path),
                    "label": label,
                    "source": "new_chameleon_confirmation",
                }
            )
    return pd.DataFrame(rows)


def r0_mapping(protocol: dict[str, object]) -> pd.Series:
    parent = protocol["parent"]
    frames = []
    for key in (
        "r0_registered_real_scores",
        "r0_old_chameleon_scores",
    ):
        frame = pd.read_csv(Path(str(parent[key])))
        frames.append(frame[["path", "codec_robust_resnet"]])
    values = pd.concat(frames, ignore_index=True)
    values["_key"] = values["path"].astype(str).str.lower()
    values = values.drop_duplicates("_key")
    return values.set_index("_key")["codec_robust_resnet"]


def attach_r0(
    frame: pd.DataFrame, mapping: pd.Series
) -> pd.DataFrame:
    output = frame.copy()
    output["R0"] = output["path"].astype(str).str.lower().map(mapping)
    if output["R0"].isna().any():
        raise RuntimeError("Missing frozen R0 calibration scores")
    return output


def upper_p(calibration: np.ndarray, score: np.ndarray) -> np.ndarray:
    return (
        1
        + np.sum(calibration[None, :] >= score[:, None], axis=1)
    ) / (len(calibration) + 1)


def score_hybrid(
    frame: pd.DataFrame,
    calibration: pd.DataFrame,
) -> pd.DataFrame:
    output = frame.copy()
    r0_values = []
    d2b_values = []
    for _, group in calibration.groupby("source"):
        r0_values.append(
            upper_p(
                group["R0"].to_numpy(np.float64),
                output["R0"].to_numpy(np.float64),
            )
        )
        d2b_values.append(
            upper_p(
                group["D2b_logit"].to_numpy(np.float64),
                output["D2b_logit"].to_numpy(np.float64),
            )
        )
    output["p_R0"] = np.max(np.stack(r0_values, axis=1), axis=1)
    output["p_D2b"] = np.max(
        np.stack(d2b_values, axis=1), axis=1
    )
    output["T_R0"] = -np.log(output["p_R0"])
    output["T_D2b"] = -np.log(output["p_D2b"])
    output["T_R0D"] = (
        0.60 * output["T_R0"] + 0.40 * output["T_D2b"]
    )
    return output


def bootstrap_auc(
    frame: pd.DataFrame, replicates: int, seed: int
) -> list[float]:
    real = frame[frame["label"] == "real"]["T_R0D"].to_numpy()
    fake = frame[frame["label"] == "fake"]["T_R0D"].to_numpy()
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled_real = real[
            rng.integers(0, len(real), size=len(real))
        ]
        sampled_fake = fake[
            rng.integers(0, len(fake), size=len(fake))
        ]
        labels = np.concatenate(
            (
                np.zeros(len(real), dtype=np.int64),
                np.ones(len(fake), dtype=np.int64),
            )
        )
        values[index] = roc_auc_score(
            labels, np.concatenate((sampled_real, sampled_fake))
        )
    return np.quantile(values, (0.025, 0.975)).tolist()


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Hybrid confirmation protocol is not locked")
    verify(protocol)
    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )
    if manifest["protocol_sha256"] != sha256(args.protocol):
        raise RuntimeError("Manifest/protocol mismatch")
    if not manifest["selection_before_scores"]:
        raise RuntimeError("Manifest selection was not pre-score")
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("Scores were read during selection")
    rows = record_frame(manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = protocol["parent"]
    model = load_r0(Path(str(parent["r0_checkpoint"])), device)
    rows["R0"] = score_r0(
        model, rows["path"].astype(str).tolist(), device
    )
    v1 = protocol_from_json(
        Path(str(parent["bank_v1_protocol"]))
    )
    d2b = score_d2b_real(
        v1,
        rows[["path", "source", "label"]].copy(),
        args.output,
        cache_name="confirmation_d2b_scores.csv",
    )
    if d2b["path"].astype(str).tolist() != rows[
        "path"
    ].astype(str).tolist():
        raise RuntimeError("R0/D2b confirmation order mismatch")
    rows["D2b_logit"] = d2b["D2b_logit"].to_numpy()

    mapping = r0_mapping(protocol)
    expert = attach_r0(
        pd.read_csv(
            Path(str(parent["expert_calibration_paths_and_d2b"]))
        ),
        mapping,
    )
    fusion = attach_r0(
        pd.read_csv(
            Path(str(parent["fusion_calibration_paths_and_d2b"]))
        ),
        mapping,
    )
    scored_fusion = score_hybrid(fusion, expert)
    source_thresholds = {
        str(source): float(
            np.quantile(
                group["T_R0D"], 0.95, method="higher"
            )
        )
        for source, group in scored_fusion.groupby("source")
    }
    threshold = max(source_thresholds.values())
    scores = score_hybrid(rows, expert)
    real = scores[scores["label"] == "real"]
    fake = scores[scores["label"] == "fake"]
    labels = (scores["label"] == "fake").to_numpy(np.int64)
    auc = float(roc_auc_score(labels, scores["T_R0D"]))
    ap = float(average_precision_score(labels, scores["T_R0D"]))
    ci = bootstrap_auc(
        scores,
        int(protocol["confirmation"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 9000,
    )
    real_fpr = float(np.mean(real["T_R0D"] > threshold))
    fake_tpr = float(np.mean(fake["T_R0D"] > threshold))
    balanced_accuracy = 0.5 * (1.0 - real_fpr + fake_tpr)
    gate_config = protocol["confirmation"]["gates"]
    gates = {
        "auroc": auc > float(gate_config["auroc_above"]),
        "auroc_lower_ci": ci[0]
        > float(gate_config["auroc_lower_ci_above"]),
        "real_fpr": real_fpr
        < float(gate_config["real_fpr_below"]),
        "balanced_accuracy": balanced_accuracy
        > float(gate_config["balanced_accuracy_above"]),
    }
    passed = all(gates.values())
    scores.to_csv(args.output / "scores.csv", index=False)
    metrics = {
        "verdict": "PASS" if passed else "FAIL",
        "all_gates_passed": passed,
        "real_count": len(real),
        "fake_count": len(fake),
        "auroc": auc,
        "auroc_ci95": ci,
        "average_precision": ap,
        "fixed_threshold": threshold,
        "source_thresholds": source_thresholds,
        "real_fpr": real_fpr,
        "fake_tpr": fake_tpr,
        "balanced_accuracy": balanced_accuracy,
        "branch_auroc": {
            "R0": float(roc_auc_score(labels, scores["R0"])),
            "D2b": float(
                roc_auc_score(labels, scores["D2b_logit"])
            ),
            "R0D": auc,
        },
        "gates": gates,
        "protocol_sha256": sha256(args.protocol),
        "manifest_sha256": sha256(args.manifest),
        "scores_sha256": sha256(args.output / "scores.csv"),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(
            [
                "# Hybrid R0-D2b independent-block confirmation",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                (
                    f"- AUROC: **{auc:.4f}** "
                    f"(95% CI {ci[0]:.4f}–{ci[1]:.4f})"
                ),
                f"- R0 branch AUROC: {metrics['branch_auroc']['R0']:.4f}",
                (
                    "- D2b branch AUROC: "
                    f"{metrics['branch_auroc']['D2b']:.4f}"
                ),
                f"- Fixed-threshold real FPR: {real_fpr:.4f}",
                f"- Fixed-threshold fake TPR: {fake_tpr:.4f}",
                f"- Balanced accuracy: {balanced_accuracy:.4f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
