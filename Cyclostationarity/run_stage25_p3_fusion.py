from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_r1_p3_fusion as fusion
from cyclo_pilot.csd import protocol_from_json, sha256
from run_hybrid_r0d_confirmation import load_r0, score_r0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Develop a strict stage-25 visual + P3 fusion without "
            "using Chameleon for fitting, selection, or thresholding."
        )
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("stage25_p3_fusion_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/stage25_p3_fusion_v1"),
    )
    return parser.parse_args()


def verify_parents(protocol: dict[str, object]) -> None:
    for item in protocol["parents"]:
        path = Path(str(item["path"]))
        actual = sha256(path).lower()
        expected = str(item["sha256"]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Frozen parent changed: {path}: {actual} != {expected}"
            )


def score_visual(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    cache: Path,
    device: torch.device,
) -> pd.DataFrame:
    expected = fusion.path_key(frame["path"]).tolist()
    if cache.exists():
        cached = pd.read_csv(cache)
        if fusion.path_key(cached["path"]).tolist() != expected:
            raise RuntimeError(f"Cached path order changed: {cache}")
        return cached
    output = frame.copy()
    output["R1"] = score_r0(
        model, output["path"].astype(str).tolist(), device
    )
    output.to_csv(cache, index=False)
    return output


def genimage_development(
    visual_path: Path, p3_path: Path
) -> pd.DataFrame:
    visual = pd.read_csv(visual_path)[
        ["path", "label", "generator", "score"]
    ].copy()
    visual["label"] = np.where(
        visual["label"].astype(int) == 1, "fake", "real"
    )
    visual = visual.rename(columns={"score": "R1"})
    p3 = pd.read_csv(p3_path)
    return fusion.keyed_merge(visual, p3, ["S_P3"])


def chameleon_old(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)[
        ["path", "label", "stage25_visual", "S_P3"]
    ].copy()
    return frame.rename(columns={"stage25_visual": "R1"})


def chameleon_new_block(
    name: str,
    path_source: Path,
    p3_source: Path,
    model: torch.nn.Module,
    output: Path,
    device: torch.device,
) -> pd.DataFrame:
    paths = pd.read_csv(path_source)[["path", "label"]].copy()
    visual = score_visual(
        model,
        paths,
        output / f"{name}_visual25_raw.csv",
        device,
    )
    p3 = pd.read_csv(p3_source)
    return fusion.keyed_merge(visual, p3, ["S_P3"])


def clean_selection_results(
    values: dict[str, dict[str, object]],
) -> dict[str, dict[str, object]]:
    return {
        name: {
            key: item
            for key, item in result.items()
            if key != "fold_models"
        }
        for name, result in values.items()
    }


def write_report(output: Path, metrics: dict[str, object]) -> None:
    selected = metrics["selection"]["winner"]
    lines = [
        "# Stage-25 visual + P3 fusion development",
        "",
        f"- Selected candidate: **{selected}**",
        f"- Fusion approval: **{metrics['selection']['approved']}**",
        "- Chameleon samples used for visual/P3 training, fusion "
        "selection, or threshold: **0**",
        "- The hybrid is Chameleon-data zero-shot but not Real-Only.",
        "",
        "## Generator-LOO selection",
        "",
        "| Candidate | Macro AUROC | Minimum-generator AUROC |",
        "|---|---:|---:|",
    ]
    ordered = sorted(
        metrics["candidate_selection"].items(),
        key=lambda item: (
            item[1]["minimum_generator_auroc"],
            item[1]["macro_auroc"],
        ),
        reverse=True,
    )
    for name, value in ordered:
        lines.append(
            f"| {name} | {value['macro_auroc']:.4f} | "
            f"{value['minimum_generator_auroc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Frozen-score audits",
            "",
            "| Dataset | Branch | AUROC | FPR | TPR | BA |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    branch_labels = {
        "R1": "visual25",
        "P3": "P3",
        "fusion": "fusion",
    }
    for dataset, result in metrics["datasets"].items():
        for branch in ("R1", "P3", "fusion"):
            value = result[branch]
            lines.append(
                f"| {dataset} | {branch_labels[branch]} | "
                f"{value['auroc']:.4f} | {value['real_fpr']:.2%} | "
                f"{value['fake_tpr']:.2%} | "
                f"{value['balanced_accuracy']:.2%} |"
            )
    lines.extend(
        [
            "",
            "The Chameleon images were excluded from all fitting and "
            "threshold operations. Because prior Chameleon results had "
            "already influenced the research direction, these audits "
            "remain exploratory rather than pristine confirmations.",
        ]
    )
    output.joinpath("report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Stage-25 + P3 fusion protocol is not locked")
    verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    data = protocol["data"]

    training_metrics = json.loads(
        Path(str(data["visual_training_metrics"])).read_text(
            encoding="utf-8"
        )
    )
    if training_metrics["completed_stages"] != ["25"]:
        raise RuntimeError("Expected exactly the frozen stage-25 model")
    if training_metrics["target_source_samples_read"] != 0:
        raise RuntimeError("Chameleon entered visual training")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    visual_model = load_r0(
        Path(str(data["visual_checkpoint"])), device
    )
    p3_train = fusion.p3_train_scores(protocol)
    fusion.assert_no_chameleon(p3_train, "fusion training")
    train = score_visual(
        visual_model,
        p3_train,
        args.output / "visual25_genimage_train_scores.csv",
        device,
    )

    visual_real = pd.read_csv(
        Path(str(data["visual_real_calibration"]))
    ).rename(columns={"score": "R1"})
    p3_real = pd.read_csv(
        Path(str(data["registered_p3_real_scores"]))
    )
    registered = fusion.keyed_merge(
        visual_real, p3_real, ["S_P3"]
    )
    allowed_sources = {
        str(source) for source in protocol["real_calibration"]["sources"]
    }
    registered = registered[
        registered["source"].astype(str).isin(allowed_sources)
    ].copy()
    calibration = registered[
        registered["role"] == "threshold_calibration"
    ].copy()
    heldout = registered[registered["role"] == "heldout_gate"].copy()
    fusion.assert_no_chameleon(
        calibration, "fusion standardization/threshold"
    )
    fusion.assert_no_chameleon(heldout, "fusion real gate")
    if set(calibration["source"].astype(str)) != allowed_sources:
        raise RuntimeError("Missing real calibration source")
    center, scale = fusion.robust_fit(
        calibration[["R1", "S_P3"]].to_numpy(np.float64)
    )

    winner, selection_results, selection = fusion.select_candidate(
        train, center, scale, protocol
    )
    candidates = fusion.candidate_definitions(protocol)
    final_model = fusion.fit_final_candidate(
        winner, candidates, train, center, scale
    )
    calibration["fusion"] = fusion.score_candidate(
        calibration,
        winner,
        candidates,
        center,
        scale,
        final_model,
    )
    heldout["fusion"] = fusion.score_candidate(
        heldout,
        winner,
        candidates,
        center,
        scale,
        final_model,
    )

    thresholds = {}
    source_thresholds = {}
    for name, column in (
        ("R1", "R1"),
        ("P3", "S_P3"),
        ("fusion", "fusion"),
    ):
        threshold, source_values = fusion.source_threshold(
            calibration, column
        )
        thresholds[name] = threshold
        source_thresholds[name] = source_values
    gate_fpr = {
        name: {
            "overall": float(np.mean(heldout[column] > thresholds[name])),
            "by_source": {
                str(source): float(
                    np.mean(group[column] > thresholds[name])
                )
                for source, group in heldout.groupby("source")
            },
        }
        for name, column in (
            ("R1", "R1"),
            ("P3", "S_P3"),
            ("fusion", "fusion"),
        )
    }
    gate = protocol["real_calibration"]["gate"]
    gate_passed = (
        gate_fpr["fusion"]["overall"]
        <= float(gate["overall_fpr_at_most"])
        and max(gate_fpr["fusion"]["by_source"].values())
        <= float(gate["each_source_fpr_at_most"])
    )

    datasets = {
        "genimage_development": genimage_development(
            Path(str(data["visual_genimage_development"])),
            Path(str(data["p3_genimage_development"])),
        ),
        "chameleon_old_block": chameleon_old(
            Path(str(data["visual_p3_chameleon_old"]))
        ),
        "chameleon_p3_block": chameleon_new_block(
            "chameleon_p3_block",
            Path(str(data["p3_block_paths"])),
            Path(str(data["p3_block_scores"])),
            visual_model,
            args.output,
            device,
        ),
        "chameleon_p5_block": chameleon_new_block(
            "chameleon_p5_block",
            Path(str(data["p5_block_paths"])),
            Path(str(data["p5_block_scores"])),
            visual_model,
            args.output,
            device,
        ),
    }
    bootstrap = int(protocol["evaluation"]["bootstrap_replicates"])
    dataset_metrics = {}
    for offset, (name, frame) in enumerate(datasets.items()):
        dataset_metrics[name] = fusion.score_dataset(
            frame,
            name,
            winner,
            candidates,
            center,
            scale,
            final_model,
            thresholds,
            args.output,
            bootstrap,
            int(protocol["seed"]) + offset * 1000,
        )

    real_gate = {
        "passed": bool(gate_passed),
        "metrics": gate_fpr,
    }
    metrics = {
        "status": "EXPLORATORY_STAGE25_P3_FUSION",
        "protocol_sha256": sha256(args.protocol),
        "semantic_branch_mapping": {
            "R1_internal_column": "strict stage-25 visual model",
            "P3": "frozen conditional spectral operator",
        },
        "is_real_only": False,
        "is_chameleon_data_zero_shot": True,
        "chameleon_samples_used_for_visual_or_p3_training": 0,
        "chameleon_samples_used_for_fusion_fit_selection_threshold": 0,
        "confirmation_status": (
            "exploratory because prior Chameleon results influenced "
            "the research direction"
        ),
        "real_standardization": {
            "sources": sorted(allowed_sources),
            "center": center.tolist(),
            "scale": scale.tolist(),
        },
        "candidate_selection": clean_selection_results(
            selection_results
        ),
        "selection": selection,
        "final_model": final_model,
        "thresholds": thresholds,
        "source_thresholds": source_thresholds,
        "heldout_real_gate": real_gate,
        "datasets": dataset_metrics,
        "artifacts": {
            "visual25_genimage_train_scores_sha256": sha256(
                args.output / "visual25_genimage_train_scores.csv"
            ),
            "visual25_p3_block_scores_sha256": sha256(
                args.output / "chameleon_p3_block_visual25_raw.csv"
            ),
            "visual25_p5_block_scores_sha256": sha256(
                args.output / "chameleon_p5_block_visual25_raw.csv"
            ),
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    write_report(args.output, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
