from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_scpg_experts_v1 as expert_v1
import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import (
    extract_gain_features,
    fit_crw_reference,
    load_full_predictor,
    reference_to_arrays,
    score_crw,
)
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired SCPG comparison with the 1K-real predictor."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("scpg_v4_1k_genimage_protocol.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_v4_1k_genimage"),
    )
    return parser.parse_args()


def verify_parent(protocol: dict[str, object]) -> None:
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("predictor_metrics", "predictor_metrics_sha256"),
        ("predictor_split", "predictor_split_sha256"),
        ("detector_manifest", "detector_manifest_sha256"),
        ("d0_protocol", "d0_protocol_sha256"),
        ("old_expert_scores", "old_expert_scores_sha256"),
        ("old_expert_metrics", "old_expert_metrics_sha256"),
    ):
        path = Path(str(protocol["parent"][path_key]))
        if sha256(path).lower() != str(
            protocol["parent"][hash_key]
        ).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def validate_manifest(
    protocol: dict[str, object],
    manifest: dict[str, object],
    predictor_split: dict[str, object],
) -> None:
    data = protocol["data"]
    expected = {
        "train_real": int(data["train_real"]),
        "validation_real": int(data["validation_real"]),
    }
    if len(manifest["train"]["real"]) != expected["train_real"]:
        raise RuntimeError("Unexpected detector train-real count")
    if (
        len(manifest["validation"]["real"])
        != expected["validation_real"]
    ):
        raise RuntimeError("Unexpected detector validation-real count")
    generators = list(data["generators"])
    for split, count_key in (
        ("train", "train_fake_per_generator"),
        ("validation", "validation_fake_per_generator"),
    ):
        if set(manifest[split]["fake"]) != set(generators):
            raise RuntimeError(f"Unexpected {split} generator set")
        expected_count = int(data[count_key])
        for generator in generators:
            if len(manifest[split]["fake"][generator]) != expected_count:
                raise RuntimeError(
                    f"Unexpected {split} count for {generator}"
                )
    detector_real_names = {
        Path(path).name.lower()
        for split in ("train", "validation")
        for path in manifest[split]["real"]
    }
    predictor_names = {
        Path(path).name.lower()
        for split in (
            "pred_train",
            "pred_validation",
            "white",
            "calibration",
            "test_real",
        )
        for path in predictor_split[split]
    }
    overlap = detector_real_names & predictor_names
    if overlap:
        raise RuntimeError(
            f"Predictor/detector real basename overlap: {len(overlap)}"
        )


def fit_references(
    protocol: dict[str, object],
    predictor_split: dict[str, object],
    model: torch.nn.Module,
    checkpoint: dict[str, object],
    device: torch.device,
    wavelet_config: CSDPatchConfig,
    border: int,
    output: Path,
) -> tuple[object, object, dict[str, object]]:
    specification = protocol["reference"]
    white_paths = [
        Path(path)
        for path in predictor_split[str(specification["fit_split"])][
            : int(specification["fit_count"])
        ]
    ]
    calibration_paths = [
        Path(path)
        for path in predictor_split[
            str(specification["calibration_split"])
        ][: int(specification["calibration_count"])]
    ]

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    print("Fitting 1K-predictor common-Q75 references...", flush=True)
    white = extract_gain_features(
        white_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        luma_loader=q75_loader,
    )
    calibration = extract_gain_features(
        calibration_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        luma_loader=q75_loader,
    )
    references: dict[str, object] = {}
    audits: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {}
    mad_floor = float(specification["mad_floor"])
    for name, count in specification["feature_families"].items():
        reference, audit = fit_crw_reference(
            white.gains, int(count), mad_floor
        )
        prefix = f"q75_{name}"
        references[name] = reference
        audits[name] = audit
        arrays.update(reference_to_arrays(prefix, reference))
        scores, _ = score_crw(calibration.gains, reference)
        arrays[f"{prefix}_calibration"] = np.sort(scores)
    np.savez_compressed(output / "references.npz", **arrays)
    return references["GM"], references["GMN"], audits


def split_frames(
    frame: pd.DataFrame, generators: list[str]
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    real = frame[frame["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: frame[
            (frame["label"] == "fake")
            & (frame["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    return real, fake


class ColumnScore:
    def __init__(self, column: str):
        self.column = column

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.column].to_numpy(dtype=np.float64)


def paired_bootstrap_delta(
    new: pd.DataFrame,
    old: pd.DataFrame,
    generators: list[str],
    replicates: int,
    seed: int,
) -> dict[str, object]:
    keys = ["path", "label", "generator"]
    old_columns = old[keys + ["SCPG_experts"]].rename(
        columns={"SCPG_experts": "old_score"}
    )
    paired = new[keys + ["SCPG_experts"]].merge(
        old_columns, on=keys, how="inner", validate="one_to_one"
    )
    if len(paired) != len(new):
        raise RuntimeError("Old/new validation paths do not pair exactly")
    real = paired[paired["label"] == "real"].reset_index(drop=True)
    fake = {
        generator: paired[
            (paired["label"] == "fake")
            & (paired["generator"] == generator)
        ].reset_index(drop=True)
        for generator in generators
    }
    point_new = float(
        np.mean(
            [
                global_v2.auc(
                    real["SCPG_experts"].to_numpy(),
                    frame["SCPG_experts"].to_numpy(),
                )
                for frame in fake.values()
            ]
        )
    )
    point_old = float(
        np.mean(
            [
                global_v2.auc(
                    real["old_score"].to_numpy(),
                    frame["old_score"].to_numpy(),
                )
                for frame in fake.values()
            ]
        )
    )
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_index = rng.integers(0, len(real), size=len(real))
        new_aucs = []
        old_aucs = []
        for frame in fake.values():
            fake_index = rng.integers(0, len(frame), size=len(frame))
            new_aucs.append(
                global_v2.auc(
                    real["SCPG_experts"].to_numpy()[real_index],
                    frame["SCPG_experts"].to_numpy()[fake_index],
                )
            )
            old_aucs.append(
                global_v2.auc(
                    real["old_score"].to_numpy()[real_index],
                    frame["old_score"].to_numpy()[fake_index],
                )
            )
        deltas[replicate] = np.mean(new_aucs) - np.mean(old_aucs)
    ci = np.quantile(deltas, (0.025, 0.975)).tolist()
    point_delta = point_new - point_old
    if ci[0] > 0.0:
        verdict = "success"
    elif point_delta > 0.0:
        verdict = "promising"
    else:
        verdict = "no_improvement"
    return {
        "new_macro_auc": point_new,
        "old_macro_auc": point_old,
        "delta": point_delta,
        "delta_ci95": ci,
        "bootstrap_replicates": replicates,
        "verdict": verdict,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("SCPG-v4 protocol is not locked")
    verify_parent(protocol)
    parent = protocol["parent"]
    d0 = protocol_from_json(Path(str(parent["d0_protocol"])))
    manifest = json.loads(
        Path(str(parent["detector_manifest"])).read_text(
            encoding="utf-8"
        )
    )
    predictor_split = json.loads(
        Path(str(parent["predictor_split"])).read_text(
            encoding="utf-8"
        )
    )
    validate_manifest(protocol, manifest, predictor_split)
    args.output.mkdir(parents=True, exist_ok=True)

    resolution = int(protocol["preprocessing"]["input_resolution"])
    wavelet = d0["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=resolution,
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    border = int(wavelet["excluded_border_pixels"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_full_predictor(
        Path(str(parent["checkpoint"])), device
    )
    reference_gm, reference_gmn, reference_audits = fit_references(
        protocol,
        predictor_split,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        args.output,
    )
    generators = list(protocol["data"]["generators"])
    train = global_v2.extract_rows(
        [Path(path) for path in manifest["train"]["real"]],
        {
            generator: [Path(path) for path in paths]
            for generator, paths in manifest["train"]["fake"].items()
        },
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    train_path = args.output / "train_features.csv"
    train.to_csv(train_path, index=False)
    real_train, fake_train = split_frames(train, generators)

    global_protocol = {
        "candidate_models": protocol["global_detector"][
            "candidate_models"
        ]
    }
    global_selected, global_selection = global_v2.select_candidate(
        train, generators, global_protocol
    )
    global_model = global_v2.fit_candidate(
        global_selected,
        real_train.iloc[:192],
        {
            generator: frame.iloc[:192]
            for generator, frame in fake_train.items()
        },
    )
    global_threshold, global_calibration_bacc = (
        global_v2.choose_threshold(
            global_model,
            real_train.iloc[192:256],
            {
                generator: frame.iloc[192:256]
                for generator, frame in fake_train.items()
            },
        )
    )

    expert_protocol = {
        "expert": {"C": protocol["expert_detector"]["C"]},
        "aggregators": protocol["expert_detector"]["aggregators"],
        "radial_blend": {
            "expert_weight": protocol["expert_detector"][
                "expert_weight"
            ]
        },
    }
    expert_selected, expert_selection = expert_v1.select_candidate(
        train, generators, expert_protocol
    )
    expert_fit_real = real_train.iloc[:192]
    experts = [
        expert_v1.fit_expert(
            generator,
            expert_fit_real,
            frame.iloc[:192],
            float(expert_selected["C"]),
        )
        for generator, frame in fake_train.items()
    ]
    calibration = pd.concat(
        [
            real_train.iloc[192:256],
            *[
                frame.iloc[192:256]
                for frame in fake_train.values()
            ],
        ],
        ignore_index=True,
    )
    calibration["expert_score"] = expert_v1.combined_score(
        experts,
        expert_fit_real,
        calibration,
        str(expert_selected["aggregator"]),
        float(expert_selected["expert_weight"]),
    )
    expert_threshold, expert_calibration_bacc = (
        global_v2.choose_threshold(
            ColumnScore("expert_score"),
            calibration[calibration["label"] == "real"],
            {
                generator: calibration[
                    (calibration["label"] == "fake")
                    & (calibration["generator"] == generator)
                ]
                for generator in generators
            },
        )
    )
    frozen = {
        "global": {
            "selected_candidate": global_selected,
            "model": global_model.as_dict(),
            "threshold": global_threshold,
            "calibration_generator_macro_balanced_accuracy": (
                global_calibration_bacc
            ),
            "selection": global_selection,
        },
        "experts": {
            "selected_candidate": expert_selected,
            "models": [expert.as_dict() for expert in experts],
            "threshold": expert_threshold,
            "calibration_generator_macro_balanced_accuracy": (
                expert_calibration_bacc
            ),
            "selection": expert_selection,
        },
        "references_sha256": sha256(args.output / "references.npz"),
        "protocol_sha256": sha256(args.protocol),
        "validation_features_read": False,
    }
    frozen_path = args.output / "frozen_model.json"
    frozen_path.write_text(
        json.dumps(frozen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    validation = global_v2.extract_rows(
        [Path(path) for path in manifest["validation"]["real"]],
        {
            generator: [Path(path) for path in paths]
            for generator, paths in manifest["validation"]["fake"].items()
        },
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        reference_gm,
        reference_gmn,
    )
    validation["SCPG_global"] = global_model.score(validation)
    validation["SCPG_experts"] = expert_v1.combined_score(
        experts,
        expert_fit_real,
        validation,
        str(expert_selected["aggregator"]),
        float(expert_selected["expert_weight"]),
    )
    scores_path = args.output / "validation_scores.csv"
    validation.to_csv(scores_path, index=False)
    evaluations = {
        "T_GM": global_v2.evaluate_scores(
            validation,
            generators,
            "T_GM",
            validation["T_GM"].to_numpy(),
        ),
        "T_GMN": global_v2.evaluate_scores(
            validation,
            generators,
            "T_GMN",
            validation["T_GMN"].to_numpy(),
        ),
        "SCPG_global": global_v2.evaluate_scores(
            validation,
            generators,
            "SCPG_global",
            validation["SCPG_global"].to_numpy(),
            global_threshold,
        ),
        "SCPG_experts": global_v2.evaluate_scores(
            validation,
            generators,
            "SCPG_experts",
            validation["SCPG_experts"].to_numpy(),
            expert_threshold,
        ),
    }
    paired = paired_bootstrap_delta(
        validation,
        pd.read_csv(Path(str(parent["old_expert_scores"]))),
        generators,
        int(protocol["primary_endpoint"][
            "paired_bootstrap_replicates"
        ]),
        int(protocol["seed"]) + 90000,
    )
    expert_ci = global_v2.bootstrap_macro_auc(
        validation,
        generators,
        validation["SCPG_experts"].to_numpy(),
        int(protocol["primary_endpoint"][
            "paired_bootstrap_replicates"
        ]),
        int(protocol["seed"]) + 91000,
    )
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "reference_audits": reference_audits,
        "global_selected": global_selected,
        "expert_selected": expert_selected,
        "validation": evaluations,
        "expert_macro_auc_ci95": expert_ci,
        "paired_primary_comparison": paired,
        "claim_boundary": protocol["claim_boundary"],
        "protocol_sha256": sha256(args.protocol),
        "references_sha256": sha256(args.output / "references.npz"),
        "train_features_sha256": sha256(train_path),
        "frozen_model_sha256": sha256(frozen_path),
        "validation_scores_sha256": sha256(scores_path),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    expert_macro = evaluations["SCPG_experts"]["macro"]
    report = [
        "# SCPG-v4 1K-real paired GenImage expansion",
        "",
        f"- Verdict: **{paired['verdict']}**",
        (
            f"- Expert Macro AUROC: {expert_macro['auroc']:.4f} "
            f"(95% CI {expert_ci[0]:.4f}–{expert_ci[1]:.4f})"
        ),
        (
            f"- Paired delta vs 128-real predictor: "
            f"{paired['delta']:+.4f} "
            f"(95% CI {paired['delta_ci95'][0]:+.4f}–"
            f"{paired['delta_ci95'][1]:+.4f})"
        ),
        (
            f"- Global Macro AUROC: "
            f"{evaluations['SCPG_global']['macro']['auroc']:.4f}"
        ),
        f"- T_GM Macro AUROC: {evaluations['T_GM']['macro']['auroc']:.4f}",
        (
            f"- T_GMN Macro AUROC: "
            f"{evaluations['T_GMN']['macro']['auroc']:.4f}"
        ),
        "",
        "This is a paired developmental comparison on the previously "
        "used GenImage validation manifest, not independent confirmation.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
