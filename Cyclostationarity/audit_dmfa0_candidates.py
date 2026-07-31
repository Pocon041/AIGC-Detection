from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import run_dmfa0 as dmfa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc frozen-candidate audit for DMFA0; never a selection run."
    )
    parser.add_argument("--protocol", type=Path, default=Path("dmfa0_protocol.json"))
    parser.add_argument("--dmfa-output", type=Path, default=Path("outputs/dmfa0"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dmfa0_candidate_audit"))
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def attach(metadata: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([metadata.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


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
    args = parse_args()
    protocol = dmfa.read_protocol(args.protocol)
    dmfa.verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transforms_file = np.load(args.dmfa_output / "transforms.npz")
    transforms = {name: transforms_file[name] for name in transforms_file.files}
    data = protocol["data"]
    real = dmfa.read_real_metadata(Path(str(data["real_metadata"])))
    calibration_meta = real.loc[
        real["role"].eq("threshold_calibration")
    ].reset_index(drop=True)
    heldout_meta = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    genimage_meta = dmfa.read_test_metadata(
        Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
    )
    block_a_meta = dmfa.read_test_metadata(
        Path(str(data["chameleon_block_a_metadata"])),
        "chameleon_a",
        "strict_zero_shot",
    )
    block_b_meta = dmfa.read_test_metadata(
        Path(str(data["chameleon_block_b_metadata"])),
        "chameleon_b",
        "strict_zero_shot",
    )
    resolution = int(protocol["preprocessing"]["resolution"])
    datasets = {
        "calibration": (
            calibration_meta,
            dmfa.extract_tokens(calibration_meta, resolution, args.workers, "audit calibration"),
        ),
        "heldout": (
            heldout_meta,
            dmfa.extract_tokens(heldout_meta, resolution, args.workers, "audit heldout"),
        ),
        "genimage": (
            genimage_meta,
            dmfa.extract_tokens(genimage_meta, resolution, args.workers, "audit GenImage"),
        ),
        "chameleon_a": (
            block_a_meta,
            dmfa.extract_tokens(block_a_meta, resolution, args.workers, "audit Chameleon A"),
        ),
        "chameleon_b": (
            block_b_meta,
            dmfa.extract_tokens(block_b_meta, resolution, args.workers, "audit Chameleon B"),
        ),
    }
    output: dict[str, object] = {
        "status": "post-hoc diagnostic only; fake metrics cannot select a model",
        "candidates": {},
    }
    rows = []
    for item in protocol["model_candidates"]:
        spec = dmfa.ModelSpec(**item)
        checkpoint = torch.load(
            args.dmfa_output / f"{spec.name}.pt", map_location=device, weights_only=True
        )
        if checkpoint["spec"] != spec.__dict__:
            raise RuntimeError(f"Checkpoint spec mismatch for {spec.name}")
        model = dmfa.make_model(spec, protocol, device)
        model.load_state_dict(checkpoint["state_dict"])
        frames = {
            name: attach(metadata, dmfa.evaluate_tokens(model, tokens, transforms, device))
            for name, (metadata, tokens) in datasets.items()
        }
        dmfa.calibrate_scores(
            frames["calibration"],
            {name: frame for name, frame in frames.items()},
        )
        score_names = [
            column
            for column in frames["genimage"]
            if column.startswith("S_")
            and (column.endswith("_high") or column.endswith("_typicality"))
        ]
        candidate: dict[str, object] = {"spec": spec.__dict__, "scores": {}}
        chameleon = pd.concat(
            [frames["chameleon_a"], frames["chameleon_b"]], ignore_index=True
        )
        for score in score_names:
            threshold, _ = dmfa.source_worst_threshold(
                frames["calibration"], score, float(protocol["score"]["real_quantile"])
            )
            fpr = dmfa.real_fpr(frames["heldout"], score, threshold)
            gen = generator_metrics(frames["genimage"], score)
            values = {
                "genimage_macro": gen["macro"],
                "genimage_minimum": gen["minimum"],
                "genimage_by_generator": gen["by_generator"],
                "chameleon_combined": auc(chameleon, score),
                "chameleon_a": auc(frames["chameleon_a"], score),
                "chameleon_b": auc(frames["chameleon_b"], score),
                "heldout_real_fpr": fpr,
            }
            candidate["scores"][score] = values
            rows.append(
                {
                    "model": spec.name,
                    "family": spec.family,
                    "components": spec.components,
                    "rank": spec.rank,
                    "score": score,
                    "genimage_macro": gen["macro"],
                    "genimage_minimum": gen["minimum"],
                    "chameleon_combined": values["chameleon_combined"],
                    "heldout_real_fpr": fpr["overall"],
                }
            )
        output["candidates"][spec.name] = candidate
        print(f"Audited frozen candidate {spec.name}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output / "candidate_score_table.csv", index=False)
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
    nll = table.loc[table["score"].eq("S_nll_mean_typicality")].sort_values(
        "genimage_macro", ascending=False
    )
    geometry = table.loc[
        table["score"].isin(
            ["S_perp_mean_high", "S_perp_mean_typicality", "S_parallel_mean_typicality"]
        )
    ].sort_values("genimage_macro", ascending=False)
    report = (
        "# DMFA0 frozen-candidate audit\n\n"
        "This is a post-hoc mechanism diagnostic and cannot select a detector.\n\n"
        "## NLL typicality\n\n```text\n"
        + nll[["model", "genimage_macro", "genimage_minimum", "chameleon_combined"]]
        .to_string(index=False)
        + "\n```\n\n## Geometry branches\n\n```text\n"
        + geometry.head(16)[
            ["model", "score", "genimage_macro", "genimage_minimum", "chameleon_combined"]
        ].to_string(index=False)
        + "\n```\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
