from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from cyclo_pilot.csd import protocol_from_json, sha256
from run_operator_bank_v1 import (
    merge_experts,
    score_d2b_real,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run hybrid operator bank V2."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("operator_bank_v2_protocol.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/operator_bank_v2")
    )
    return parser.parse_args()


def verify(protocol: dict[str, object]) -> None:
    parent = protocol["parents"]
    pairs = (
        ("bank_v1_protocol", "bank_v1_protocol_sha256"),
        ("resnet_checkpoint", "resnet_checkpoint_sha256"),
        ("resnet_config", "resnet_config_sha256"),
        ("resnet_model_code", "resnet_model_code_sha256"),
        ("resnet_training_code", "resnet_training_code_sha256"),
        (
            "base_registered_real_scores",
            "base_registered_real_scores_sha256",
        ),
        (
            "old_chameleon_bank_scores",
            "old_chameleon_bank_scores_sha256",
        ),
        (
            "old_chameleon_resnet_scores",
            "old_chameleon_resnet_scores_sha256",
        ),
        ("p3_confirmation_paths", "p3_confirmation_paths_sha256"),
        (
            "p3_confirmation_resnet_scores",
            "p3_confirmation_resnet_scores_sha256",
        ),
        ("p5_holdout_paths", "p5_holdout_paths_sha256"),
        (
            "p5_holdout_resnet_scores",
            "p5_holdout_resnet_scores_sha256",
        ),
    )
    for path_key, hash_key in pairs:
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")


def keyed_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    a = left.copy()
    b = right.copy()
    a["_key"] = a["path"].astype(str).str.lower()
    b["_key"] = b["path"].astype(str).str.lower()
    output = a.merge(
        b[["_key", *columns]], on="_key", validate="one_to_one"
    )
    if len(output) != len(a) or len(output) != len(b):
        raise RuntimeError(
            f"Path mismatch: {len(a)} vs {len(b)} vs {len(output)}"
        )
    return output.drop(columns="_key")


def deterministic_split(
    frame: pd.DataFrame,
    source: str,
    seed: int,
    expert_count: int,
    fusion_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = frame.copy()
    values["_order"] = values["path"].astype(str).str.lower().map(
        lambda path: hashlib.sha256(
            f"{seed}|{path}".encode("utf-8")
        ).hexdigest()
    )
    values = values.sort_values("_order").drop(columns="_order")
    values["source"] = source
    expert = values.iloc[:expert_count].copy()
    fusion = values.iloc[
        expert_count : expert_count + fusion_count
    ].copy()
    heldout = values.iloc[expert_count + fusion_count :].copy()
    return expert, fusion, heldout


def upper_p(calibration: np.ndarray, score: np.ndarray) -> np.ndarray:
    return (
        1
        + np.sum(calibration[None, :] >= score[:, None], axis=1)
    ) / (len(calibration) + 1)


def union_p(
    frame: pd.DataFrame,
    calibration: pd.DataFrame,
    column: str,
) -> np.ndarray:
    values = []
    for _, source_calibration in calibration.groupby("source"):
        values.append(
            upper_p(
                source_calibration[column].to_numpy(np.float64),
                frame[column].to_numpy(np.float64),
            )
        )
    return np.max(np.stack(values, axis=1), axis=1)


def score(
    frame: pd.DataFrame, expert_calibration: pd.DataFrame
) -> pd.DataFrame:
    output = frame.copy()
    output["p_ResNet"] = union_p(
        output, expert_calibration, "resnet50"
    )
    output["p_D2b"] = union_p(
        output, expert_calibration, "D2b_logit"
    )
    output["F_RD"] = -np.log(output["p_ResNet"]) - np.log(
        output["p_D2b"]
    )
    return output


def auc(frame: pd.DataFrame) -> float:
    return float(
        roc_auc_score(
            (frame["label"] == "fake").to_numpy(np.int64),
            frame["F_RD"].to_numpy(np.float64),
        )
    )


def bootstrap_auc(
    frame: pd.DataFrame, replicates: int, seed: int
) -> list[float]:
    real = frame[frame["label"] == "real"]
    fake = frame[frame["label"] == "fake"]
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = pd.concat(
            (
                real.iloc[rng.integers(0, len(real), len(real))],
                fake.iloc[rng.integers(0, len(fake), len(fake))],
            )
        )
        values[index] = auc(sample)
    return np.quantile(values, (0.025, 0.975)).tolist()


def evaluate(
    frame: pd.DataFrame,
    threshold: float,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, object]:
    real = frame[frame["label"] == "real"]
    fake = frame[frame["label"] == "fake"]
    return {
        "real_count": len(real),
        "fake_count": len(fake),
        "auroc": auc(frame),
        "auroc_ci95": bootstrap_auc(
            frame, bootstrap_replicates, seed
        ),
        "fixed_threshold": threshold,
        "real_fpr": float(np.mean(real["F_RD"] > threshold)),
        "fake_tpr": float(np.mean(fake["F_RD"] > threshold)),
    }


def main() -> None:
    args = parse_args()
    protocol = protocol_from_json(args.protocol)
    if not protocol.get("locked"):
        raise RuntimeError("Bank V2 protocol is not locked")
    verify(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    parent = protocol["parents"]
    seed = int(protocol["seed"])

    base = pd.read_csv(
        Path(str(parent["base_registered_real_scores"]))
    )
    old_bank = pd.read_csv(
        Path(str(parent["old_chameleon_bank_scores"]))
    )
    old_resnet = pd.read_csv(
        Path(str(parent["old_chameleon_resnet_scores"]))
    )
    old_web = keyed_merge(
        old_bank[old_bank["label"] == "real"][
            ["path", "label", "D2b_logit"]
        ],
        old_resnet[old_resnet["label"] == "real"],
        ["resnet50"],
    )
    base_calibration = base[
        base["role"] == "threshold_calibration"
    ]
    base_heldout = base[base["role"] == "heldout_gate"].copy()
    expert_parts = []
    fusion_parts = []
    for source, group in base_calibration.groupby("source"):
        expert, fusion, unused = deterministic_split(
            group,
            str(source),
            seed,
            expert_count=64,
            fusion_count=64,
        )
        if len(unused):
            raise RuntimeError("Unexpected unused base calibration")
        expert_parts.append(expert)
        fusion_parts.append(fusion)
    web_expert, web_fusion, web_heldout = deterministic_split(
        old_web,
        "web_chameleon",
        seed,
        expert_count=128,
        fusion_count=128,
    )
    expert_parts.append(web_expert)
    fusion_parts.append(web_fusion)
    expert_calibration = pd.concat(expert_parts, ignore_index=True)
    fusion_calibration = pd.concat(fusion_parts, ignore_index=True)
    registered_heldout = pd.concat(
        (base_heldout, web_heldout), ignore_index=True
    )
    scored_fusion_calibration = score(
        fusion_calibration, expert_calibration
    )
    source_thresholds = {
        str(source): float(
            np.quantile(
                group["F_RD"], 0.95, method="higher"
            )
        )
        for source, group in scored_fusion_calibration.groupby("source")
    }
    threshold = max(source_thresholds.values())
    scored_heldout = score(registered_heldout, expert_calibration)
    fpr_by_source = {
        str(source): float(np.mean(group["F_RD"] > threshold))
        for source, group in scored_heldout.groupby("source")
    }
    real_gate = {
        "threshold": threshold,
        "source_thresholds": source_thresholds,
        "overall_fpr": float(
            np.mean(scored_heldout["F_RD"] > threshold)
        ),
        "fpr_by_source": fpr_by_source,
    }
    expert_calibration.to_csv(
        args.output / "expert_calibration.csv", index=False
    )
    scored_fusion_calibration.to_csv(
        args.output / "fusion_calibration.csv", index=False
    )
    scored_heldout.to_csv(
        args.output / "registered_heldout_scores.csv", index=False
    )

    v1 = protocol_from_json(
        Path(str(parent["bank_v1_protocol"]))
    )
    v1_parent = v1["parents"]
    development = {}
    for index, name in enumerate(("genimage", "dda")):
        p3_path = Path(
            str(v1_parent[f"p3_{name}_scores"])
        )
        d2b_path = Path(
            str(v1_parent[f"d2b_{name}_scores"])
        )
        bank = merge_experts(p3_path, d2b_path)
        resnet = pd.read_csv(
            Path(f"outputs/operator_bank_v1/{name}_resnet50_diagnostic.csv")
        )
        frame = keyed_merge(bank, resnet, ["resnet50"])
        frame = score(frame, expert_calibration)
        frame.to_csv(
            args.output / f"{name}_scores.csv", index=False
        )
        development[name] = evaluate(
            frame,
            threshold,
            int(protocol["evaluation"]["bootstrap_replicates"]),
            seed + 1000 + index,
        )

    audits = {}
    audit_specs = {
        "p3_confirmation": (
            "p3_confirmation_paths",
            "p3_confirmation_resnet_scores",
        ),
        "p5_holdout": (
            "p5_holdout_paths",
            "p5_holdout_resnet_scores",
        ),
    }
    for index, (name, (path_key, resnet_key)) in enumerate(
        audit_specs.items()
    ):
        paths = pd.read_csv(Path(str(parent[path_key])))[
            ["path", "label"]
        ]
        resnet = pd.read_csv(Path(str(parent[resnet_key])))
        rows = keyed_merge(paths, resnet, ["resnet50"])
        rows["source"] = "web_chameleon_audit"
        d2b = score_d2b_real(
            v1,
            rows[["path", "source", "label"]].copy(),
            args.output,
            cache_name=f"{name}_d2b_scores.csv",
        )
        frame = keyed_merge(rows, d2b, ["D2b_logit"])
        frame = score(frame, expert_calibration)
        frame.to_csv(
            args.output / f"{name}_scores.csv", index=False
        )
        audits[name] = evaluate(
            frame,
            threshold,
            int(protocol["evaluation"]["bootstrap_replicates"]),
            seed + 2000 + index,
        )

    gate_config = protocol["evaluation"]["gates"]
    gates = {
        "registered_overall_fpr": real_gate["overall_fpr"]
        <= float(
            gate_config["registered_heldout_overall_fpr_at_most"]
        ),
        "registered_each_source_fpr": max(fpr_by_source.values())
        <= float(
            gate_config["registered_heldout_each_source_fpr_at_most"]
        ),
        "genimage": development["genimage"]["auroc"]
        >= float(gate_config["genimage_auroc_at_least"]),
        "dda": development["dda"]["auroc"]
        >= float(gate_config["dda_auroc_at_least"]),
        "web_audit_auc": all(
            values["auroc"]
            >= float(gate_config["each_web_audit_auroc_at_least"])
            for values in audits.values()
        ),
        "web_audit_fpr": all(
            values["real_fpr"]
            <= float(gate_config["each_web_audit_fpr_at_most"])
            for values in audits.values()
        ),
    }
    metrics = {
        "verdict": "PASS" if all(gates.values()) else "FAIL",
        "real_gate": real_gate,
        "development": development,
        "retrospective_disjoint_web_audits": audits,
        "gates": gates,
        "protocol_sha256": sha256(args.protocol),
    }
    args.output.joinpath("metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    args.output.joinpath("report.md").write_text(
        "\n".join(
            [
                "# Hybrid mechanism operator bank V2",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                (
                    "- Registered-real heldout FPR: "
                    f"{real_gate['overall_fpr']:.4f}"
                ),
                (
                    "- GenImage AUROC: "
                    f"{development['genimage']['auroc']:.4f}"
                ),
                f"- DDA AUROC: {development['dda']['auroc']:.4f}",
                (
                    "- P3-block web audit AUROC/FPR: "
                    f"{audits['p3_confirmation']['auroc']:.4f}/"
                    f"{audits['p3_confirmation']['real_fpr']:.4f}"
                ),
                (
                    "- P5-block web audit AUROC/FPR: "
                    f"{audits['p5_holdout']['auroc']:.4f}/"
                    f"{audits['p5_holdout']['real_fpr']:.4f}"
                ),
                "",
                "The primary scalar is fixed Fisher evidence from the "
                "ResNet and D2b experts. P3 is explanatory only.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
