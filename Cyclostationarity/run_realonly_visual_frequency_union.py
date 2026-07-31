from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import run_dmfa0 as dmfa


def smooth_max(arrays: list[np.ndarray]) -> np.ndarray:
    matrix = np.stack(arrays, axis=1)
    maximum = np.max(matrix, axis=1, keepdims=True)
    return np.log(np.mean(np.exp(np.clip(matrix - maximum, -40, 0)), axis=1)) + maximum[:, 0]


def robust_scalar(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


def load_frequency_model(
    protocol: dict[str, object], device: torch.device
) -> tuple[dmfa.ConditionalDensityNet, dict[str, np.ndarray]]:
    parent_protocol = dmfa.read_protocol(Path("dmfa0_protocol.json"))
    spec = dmfa.ModelSpec("fa_r3", "factor", 1, 3)
    checkpoint = torch.load(
        "outputs/dmfa0/fa_r3.pt", map_location=device, weights_only=True
    )
    if checkpoint["spec"] != spec.__dict__:
        raise RuntimeError("Frozen frequency checkpoint spec mismatch")
    model = dmfa.make_model(spec, parent_protocol, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    saved = np.load("outputs/dmfa0/transforms.npz")
    transforms = {name: saved[name] for name in saved.files}
    return model, transforms


def frequency_real_frame(
    visual_frame: pd.DataFrame,
    model: dmfa.ConditionalDensityNet,
    transforms: dict[str, np.ndarray],
    device: torch.device,
    label: str,
) -> pd.DataFrame:
    tokens = dmfa.extract_tokens(
        visual_frame, 256, 8, label
    )
    frequency = dmfa.evaluate_tokens(model, tokens, transforms, device)
    output = visual_frame.reset_index(drop=True).copy()
    output["frequency_parallel_mean"] = frequency["parallel_mean"].to_numpy()
    output["frequency_perp_mean"] = frequency["perp_mean"].to_numpy()
    return output


def fit_calibration(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    output = {}
    for name, column in (
        ("parallel", "frequency_parallel_mean"),
        ("perp", "frequency_perp_mean"),
        ("visual_local", "visual_local_distance"),
    ):
        center, scale = robust_scalar(frame[column].to_numpy(dtype=np.float64))
        output[name] = {"column": column, "center": center, "scale": scale}
    provisional = frame.copy()
    for name in ("parallel", "perp"):
        config = output[name]
        provisional[f"Z_{name}"] = (
            provisional[str(config["column"])].to_numpy() - float(config["center"])
        ) / float(config["scale"])
    raw_frequency = smooth_max(
        [provisional["Z_parallel"].to_numpy(), provisional["Z_perp"].to_numpy()]
    )
    center, scale = robust_scalar(raw_frequency)
    output["frequency_geometry"] = {
        "column": "derived",
        "center": center,
        "scale": scale,
    }
    return output


def add_scores(
    frame: pd.DataFrame, calibration: dict[str, dict[str, float]]
) -> None:
    for name in ("parallel", "perp", "visual_local"):
        config = calibration[name]
        frame[f"Z_{name}"] = (
            frame[str(config["column"])].to_numpy(dtype=np.float64)
            - float(config["center"])
        ) / float(config["scale"])
    raw_frequency = smooth_max(
        [frame["Z_parallel"].to_numpy(), frame["Z_perp"].to_numpy()]
    )
    frequency_config = calibration["frequency_geometry"]
    frame["S_frequency_geometry"] = (
        raw_frequency - float(frequency_config["center"])
    ) / float(frequency_config["scale"])
    frame["S_visual_local"] = frame["Z_visual_local"]
    frame["S_vf_union"] = smooth_max(
        [
            frame["S_frequency_geometry"].to_numpy(),
            frame["S_visual_local"].to_numpy(),
        ]
    )


def merge_test(visual_path: Path, frequency_path: Path) -> pd.DataFrame:
    visual = pd.read_csv(visual_path)
    frequency = pd.read_csv(frequency_path)
    visual["_key"] = visual["path"].astype(str).str.lower()
    frequency["_key"] = frequency["path"].astype(str).str.lower()
    if visual["_key"].duplicated().any() or frequency["_key"].duplicated().any():
        raise RuntimeError("Duplicate test paths in deferred expert scores")
    keep = ["_key", "parallel_energy_mean", "perp_energy_mean"]
    merged = visual.merge(frequency[keep], on="_key", validate="one_to_one")
    if len(merged) != len(visual) or len(merged) != len(frequency):
        raise RuntimeError("Visual/frequency deferred test paths do not match")
    return merged.rename(
        columns={
            "parallel_energy_mean": "frequency_parallel_mean",
            "perp_energy_mean": "frequency_perp_mean",
        }
    ).drop(columns="_key")


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        path = Path(str(parent["path"]))
        if dmfa.sha256(path).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent hash mismatch: {path}")


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


def binary_metrics(
    frame: pd.DataFrame, score: str, threshold: float
) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    decision = values > threshold
    real, fake = label == 0, label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    protocol_path = Path("realonly_visual_frequency_union_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_visual_frequency_union")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transforms = load_frequency_model(protocol, device)
    real_paths = protocol["real_scores"]
    visual_real = {
        name: pd.read_csv(Path(str(path)))
        for name, path in real_paths.items()
    }
    real_frames = {
        name: frequency_real_frame(
            frame, model, transforms, device, f"VF union {name} real"
        )
        for name, frame in visual_real.items()
    }
    calibration = fit_calibration(real_frames["branch_fit"])
    for frame in real_frames.values():
        add_scores(frame, calibration)
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], primary, threshold)
    gate = protocol["real_only_gate"]
    passed = bool(
        fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_test_score_files_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "primary": primary,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "calibration": calibration,
    }
    with (output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not passed:
        (output / "report.md").write_text(
            "# Real-only visual-frequency union\n\nReal gate failed; no fake score file was read.\n",
            encoding="utf-8",
        )
        return

    verify_deferred(protocol)
    deferred = protocol["evaluation_scores"]
    test_frames = {
        name: merge_test(Path(paths["visual"]), Path(paths["frequency"]))
        for name, paths in deferred.items()
    }
    for name, frame in test_frames.items():
        add_scores(frame, calibration)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
    combined = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]], ignore_index=True
    )
    results: dict[str, object] = {"scores": {}}
    for score in ("S_vf_union", "S_frequency_geometry", "S_visual_local"):
        score_threshold, _ = dmfa.source_worst_threshold(
            real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        results["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(
                real_frames["heldout"], score, score_threshold
            ),
            "genimage": {
                **binary_metrics(test_frames["genimage"], score, score_threshold),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": binary_metrics(
                test_frames["chameleon_a"], score, score_threshold
            ),
            "chameleon_b": binary_metrics(
                test_frames["chameleon_b"], score, score_threshold
            ),
            "chameleon_combined": binary_metrics(
                combined, score, score_threshold
            ),
        }
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    result = results["scores"][primary]
    report = (
        "# Real-only visual-frequency union\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
