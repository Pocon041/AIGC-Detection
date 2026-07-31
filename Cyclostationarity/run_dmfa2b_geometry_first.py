from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_dmfa0 as dmfa
import run_dmfa2_highdim as dmfa2


def load_model(
    spec: dmfa2.HDSpec,
    parent_protocol: dict[str, object],
    device: torch.device,
) -> dmfa2.GlobalFactorDensity:
    checkpoint = torch.load(
        Path("outputs/dmfa2_highdim") / f"{spec.name}.pt",
        map_location=device,
        weights_only=True,
    )
    if checkpoint["spec"] != spec.__dict__:
        raise RuntimeError(f"Checkpoint spec mismatch for {spec.name}")
    model = dmfa2.make_model(spec, parent_protocol, device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def evaluate_real_arrays(
    metadata: pd.DataFrame,
    model: dmfa2.GlobalFactorDensity,
    x: np.ndarray,
    y: np.ndarray,
    lengths: np.ndarray,
    unconditional_patch: np.ndarray,
    device: torch.device,
) -> pd.DataFrame:
    return dmfa2.image_frame(
        metadata,
        dmfa2.score_arrays(model, x, y, device),
        lengths,
        unconditional_patch,
    )


def main() -> None:
    protocol_path = Path("dmfa2b_geometry_first_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    parent_protocol = dmfa.read_protocol(Path("dmfa2_highdim_protocol.json"))
    output = Path("outputs/dmfa2b_geometry_first")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    comparison = pd.read_csv("outputs/dmfa2_highdim/model_comparison.csv")
    geometry_audit = json.loads(
        Path("outputs/dmfa2_real_geometry_audit/metrics.json").read_text(encoding="utf-8")
    )
    minimum_gap = float(protocol["selection"]["median_image_eigengap_at_least"])
    eligible = comparison.loc[comparison["rank"] > 0].copy()
    eligible["real_eigengap"] = eligible["name"].map(
        lambda name: geometry_audit[str(name)]["image_mean_eigengap_median"]
    )
    eligible = eligible.loc[eligible["real_eigengap"] >= minimum_gap]
    if eligible.empty:
        raise RuntimeError("No geometry candidate passes the frozen eigengap rule")
    selected_name = str(eligible.sort_values("selection_nll_mean").iloc[0]["name"])
    selected_spec = next(
        dmfa2.HDSpec(**item)
        for item in parent_protocol["model_candidates"]
        if item["name"] == selected_name
    )
    diagonal_spec = next(
        dmfa2.HDSpec(**item)
        for item in parent_protocol["model_candidates"]
        if int(item["rank"]) == 0
    )
    if selected_name != str(protocol["selection"]["expected_selected_model"]):
        raise RuntimeError("Frozen geometry-first selection resolved to an unexpected model")
    selected_model = load_model(selected_spec, parent_protocol, device)
    diagonal_model = load_model(diagonal_spec, parent_protocol, device)

    transforms_file = np.load("outputs/dmfa2_highdim/transforms.npz")
    transforms = {name: transforms_file[name] for name in transforms_file.files}
    data = protocol["data"]
    real = dmfa.read_real_metadata(Path(str(data["real_metadata"])))
    reference_meta = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    selection_meta = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    resolution = int(parent_protocol["preprocessing"]["resolution"])
    reference_tokens = dmfa2.extract_tokens(
        reference_meta, resolution, 8, "DMFA2b unconditional reference"
    )
    selection_tokens = dmfa2.extract_tokens(
        selection_meta, resolution, 8, "DMFA2b selection real"
    )
    heldout_tokens = dmfa2.extract_tokens(
        heldout_meta, resolution, 8, "DMFA2b heldout real"
    )
    ref_context, ref_target, _ = dmfa2.flatten(reference_tokens)
    sel_context, sel_target, sel_lengths = dmfa2.flatten(selection_tokens)
    hold_context, hold_target, hold_lengths = dmfa2.flatten(heldout_tokens)
    _, y_ref = dmfa2.standardize(ref_context, ref_target, transforms)
    x_sel, y_sel = dmfa2.standardize(sel_context, sel_target, transforms)
    x_hold, y_hold = dmfa2.standardize(hold_context, hold_target, transforms)
    unconditional = dmfa.fit_unconditional_gaussian(
        y_ref,
        float(parent_protocol["density_model"]["unconditional_covariance_ridge"]),
    )
    unconditional_sel = dmfa.unconditional_nll(y_sel, unconditional)
    unconditional_hold = dmfa.unconditional_nll(y_hold, unconditional)
    selection_frame = evaluate_real_arrays(
        selection_meta,
        selected_model,
        x_sel,
        y_sel,
        sel_lengths,
        unconditional_sel,
        device,
    )
    heldout_frame = evaluate_real_arrays(
        heldout_meta,
        selected_model,
        x_hold,
        y_hold,
        hold_lengths,
        unconditional_hold,
        device,
    )
    diagonal_heldout = evaluate_real_arrays(
        heldout_meta,
        diagonal_model,
        x_hold,
        y_hold,
        hold_lengths,
        unconditional_hold,
        device,
    )
    branch_fit, score_calibration = dmfa2.stable_half(selection_frame, seed)
    branch_parameters = dmfa2.fit_branch_calibration(branch_fit)
    for frame in (branch_fit, score_calibration, heldout_frame):
        dmfa2.add_detection_scores(frame, branch_parameters)
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        score_calibration, primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(heldout_frame, primary, threshold)
    replicates = int(protocol["real_only_gate"]["bootstrap_replicates"])
    ci_diag = dmfa.bootstrap_mean_ci(
        heldout_frame["nll_mean"].to_numpy()
        - diagonal_heldout["nll_mean"].to_numpy(),
        replicates,
        seed + 301,
    )
    ci_unconditional = dmfa.bootstrap_mean_ci(
        heldout_frame["nll_mean"].to_numpy()
        - dmfa.aggregate_scalar(unconditional_hold, hold_lengths),
        replicates,
        seed + 302,
    )
    eigengap = float(heldout_frame["eigengap_mean"].median())
    gate = protocol["real_only_gate"]
    passed = bool(
        ci_diag[1] < 0
        and ci_unconditional[1] < 0
        and eigengap >= minimum_gap
        and fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "selected_model": selected_name,
        "eligible_real_geometry_models": eligible.to_dict(orient="records"),
        "fake_images_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "selected_minus_diag_nll_ci95": list(ci_diag),
            "selected_minus_unconditional_nll_ci95": list(ci_unconditional),
            "median_eigengap": eigengap,
            "fixed_threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "branch_calibration": branch_parameters,
    }
    with (output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    branch_fit.to_csv(output / "real_branch_fit_scores.csv", index=False)
    score_calibration.to_csv(output / "real_calibration_scores.csv", index=False)
    heldout_frame.to_csv(output / "real_heldout_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not passed:
        (output / "report.md").write_text(
            "# DMFA2b result\n\nReal-only gate failed; no fake image was read.\n",
            encoding="utf-8",
        )
        return

    test_meta = {
        "genimage": dmfa.read_test_metadata(
            Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
        ),
        "chameleon_a": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_a_metadata"])),
            "chameleon_a",
            "strict_zero_shot",
        ),
        "chameleon_b": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_b_metadata"])),
            "chameleon_b",
            "strict_zero_shot",
        ),
    }
    test_frames = {}
    for name, metadata in test_meta.items():
        tokens = dmfa2.extract_tokens(metadata, resolution, 8, f"DMFA2b {name}")
        context, target, lengths = dmfa2.flatten(tokens)
        x, y = dmfa2.standardize(context, target, transforms)
        frame = dmfa2.image_frame(
            metadata,
            dmfa2.score_arrays(selected_model, x, y, device),
            lengths,
            dmfa.unconditional_nll(y, unconditional),
        )
        dmfa2.add_detection_scores(frame, branch_parameters)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
        test_frames[name] = frame
    combined = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]],
        ignore_index=True,
    )
    evaluation: dict[str, object] = {"selected_model": selected_name, "scores": {}}
    for score in ("S_geometry_union", "S_tube_union", "S_nll_high"):
        score_threshold, _ = dmfa.source_worst_threshold(
            score_calibration, score, float(protocol["score"]["real_quantile"])
        )
        gen = dmfa2.generator_metrics(test_frames["genimage"], score)
        evaluation["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(heldout_frame, score, score_threshold),
            "genimage": {
                **dmfa2.evaluation_metrics(
                    test_frames["genimage"], score, score_threshold
                ),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": dmfa2.evaluation_metrics(
                test_frames["chameleon_a"], score, score_threshold
            ),
            "chameleon_b": dmfa2.evaluation_metrics(
                test_frames["chameleon_b"], score, score_threshold
            ),
            "chameleon_combined": dmfa2.evaluation_metrics(
                combined, score, score_threshold
            ),
        }
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, ensure_ascii=False)
    result = evaluation["scores"][primary]
    report = (
        "# DMFA2b geometry-first result\n\n"
        f"Selected `{selected_name}` using real geometry first. Gate: **PASS**.\n\n"
        f"GenImage Macro-AUROC: **{result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
