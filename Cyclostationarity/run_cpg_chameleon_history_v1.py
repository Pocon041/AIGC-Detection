from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from cyclo_pilot.codec_match import (
    JPEGHistory,
    jpeg_history,
    matched_history_jpeg_luma,
)
from cyclo_pilot.crw import (
    conformal_pvalue,
    extract_gain_features,
    load_full_predictor,
    reference_from_arrays,
    score_crw,
)
from cyclo_pilot.csd import (
    CSDPatchConfig,
    protocol_from_json,
    sha256,
)


SCORES = ("GM", "GMN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Chameleon approximate first-JPEG-history sensitivity."
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("cpg_chameleon_history_v1_protocol.json"),
    )
    parser.add_argument(
        "--d0-protocol", type=Path, default=Path("d0_protocol_v1.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/cpg_chameleon_history_v1"),
    )
    return parser.parse_args()


def auc(real: np.ndarray, fake: np.ndarray) -> float:
    labels = np.concatenate(
        (
            np.zeros(len(real), dtype=np.int64),
            np.ones(len(fake), dtype=np.int64),
        )
    )
    return float(roc_auc_score(labels, np.concatenate((real, fake))))


def bootstrap(
    real: np.ndarray,
    fake_common: np.ndarray,
    fake_matched: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    common = np.empty(replicates, dtype=np.float64)
    matched = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        real_indices = rng.integers(0, len(real), size=len(real))
        fake_indices = rng.integers(
            0, len(fake_common), size=len(fake_common)
        )
        sampled_real = real[real_indices]
        common[replicate] = auc(
            sampled_real, fake_common[fake_indices]
        )
        matched[replicate] = auc(
            sampled_real, fake_matched[fake_indices]
        )
    return {
        "common_q75_T_GM_ci95": np.quantile(
            common, (0.025, 0.975)
        ).tolist(),
        "history_matched_q75_T_GM_ci95": np.quantile(
            matched, (0.025, 0.975)
        ).tolist(),
        "history_minus_common_T_GM_ci95": np.quantile(
            matched - common, (0.025, 0.975)
        ).tolist(),
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    protocol = protocol_from_json(args.protocol)
    d0 = protocol_from_json(args.d0_protocol)
    if not protocol.get("locked"):
        raise RuntimeError("History-sensitivity protocol is not locked")
    parent = protocol["parent"]
    for path_key, hash_key in (
        ("protocol", "protocol_sha256"),
        ("manifest", "manifest_sha256"),
        ("metrics", "metrics_sha256"),
        ("scores", "scores_sha256"),
        ("references", "references_sha256"),
        ("checkpoint", "checkpoint_sha256"),
    ):
        path = Path(str(parent[path_key]))
        if sha256(path).lower() != str(parent[hash_key]).lower():
            raise RuntimeError(f"Frozen parent hash mismatch: {path}")

    manifest = json.loads(
        Path(str(parent["manifest"])).read_text(encoding="utf-8")
    )
    prior_scores = pd.read_csv(Path(str(parent["scores"])))
    real_paths = [
        Path(path)
        for path in manifest["labels"]["real"]["selected"]
    ]
    fake_paths = [
        Path(path)
        for path in manifest["labels"]["fake"]["selected"]
    ]
    if len(real_paths) != len(fake_paths):
        raise RuntimeError("The frozen real/fake selections are not paired")

    resolution = int(d0["data"]["input_resolution"])
    histories: list[JPEGHistory] = [
        jpeg_history(path, resolution) for path in real_paths
    ]
    history_by_fake = {
        str(path.resolve()).lower(): history
        for path, history in zip(fake_paths, histories, strict=True)
    }

    def matched_loader(path: Path, size: int) -> np.ndarray:
        history = history_by_fake[str(path.resolve()).lower()]
        return matched_history_jpeg_luma(
            path, size, history, 75, 2
        )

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
    reference_file = np.load(Path(str(parent["references"])))
    references = {
        name: reference_from_arrays(reference_file, f"q75_{name}")
        for name in SCORES
    }
    calibration = {
        name: np.sort(reference_file[f"q75_{name}_calibration"])
        for name in SCORES
    }
    print(
        f"Scoring approximate history-matched fake: {len(fake_paths)}",
        flush=True,
    )
    batch = extract_gain_features(
        fake_paths,
        model,
        checkpoint,
        device,
        wavelet_config,
        border,
        luma_loader=matched_loader,
    )
    rows: list[dict[str, object]] = []
    for name in SCORES:
        image_scores, subband_scores = score_crw(
            batch.gains, references[name]
        )
        for index, path in enumerate(batch.paths):
            if name == SCORES[0]:
                rows.append(
                    {
                        "pair_index": index,
                        "path": path,
                        "label": "fake",
                        "condition": "history_matched_q75",
                    }
                )
            value = float(image_scores[index])
            rows[index][f"T_{name}"] = value
            rows[index][f"p_{name}"] = conformal_pvalue(
                value, calibration[name]
            )
            for band_index, band_name in enumerate(
                batch.subband_names
            ):
                rows[index][f"{name}_{band_name}"] = float(
                    subband_scores[index, band_index]
                )
    matched_scores = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    matched_scores.to_csv(
        args.output / "history_matched_fake_scores.csv",
        index=False,
    )

    real = (
        prior_scores[
            (prior_scores["condition"] == "common_q75")
            & (prior_scores["label"] == "real")
        ]
        .sort_values("pair_index")
        .reset_index(drop=True)
    )
    fake_common = (
        prior_scores[
            (prior_scores["condition"] == "common_q75")
            & (prior_scores["label"] == "fake")
        ]
        .sort_values("pair_index")
        .reset_index(drop=True)
    )
    fake_matched = matched_scores.sort_values(
        "pair_index"
    ).reset_index(drop=True)
    point = {
        "common_q75": {
            f"T_{name}": auc(
                real[f"T_{name}"].to_numpy(),
                fake_common[f"T_{name}"].to_numpy(),
            )
            for name in SCORES
        },
        "history_matched_q75": {
            f"T_{name}": auc(
                real[f"T_{name}"].to_numpy(),
                fake_matched[f"T_{name}"].to_numpy(),
            )
            for name in SCORES
        },
    }
    boot = bootstrap(
        real["T_GM"].to_numpy(),
        fake_common["T_GM"].to_numpy(),
        fake_matched["T_GM"].to_numpy(),
        int(protocol["statistics"]["bootstrap_replicates"]),
        int(protocol["seed"]) + 90000,
    )
    margin = float(
        protocol["statistics"]["noninferiority_margin_auc"]
    )
    matched_ci = boot["history_matched_q75_T_GM_ci95"]
    delta_ci = boot["history_minus_common_T_GM_ci95"]
    gate = {
        "history_matched_T_GM_lower_ci_above_0.5": (
            matched_ci[0] > 0.5
        ),
        "history_minus_common_noninferiority_lower_ci_above_minus_0.05": (
            delta_ci[0] > -margin
        ),
    }
    gate["approximate_codec_history_survives"] = all(gate.values())
    metrics = {
        "runtime_seconds": time.perf_counter() - started,
        "device": str(device),
        "status": protocol["status"],
        "point_auc": point,
        "bootstrap": boot,
        "history_matched_internal_threshold_rates": {
            f"T_{name}": {
                "real_fpr_p_le_0.05": float(
                    np.mean(real[f"p_{name}"] <= 0.05)
                ),
                "fake_tpr_p_le_0.05": float(
                    np.mean(fake_matched[f"p_{name}"] <= 0.05)
                ),
            }
            for name in SCORES
        },
        "gate": gate,
        "claim_boundary": protocol["interpretation"],
        "protocol_sha256": sha256(args.protocol),
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = [
        "# Chameleon approximate first-JPEG-history sensitivity",
        "",
        f"- Common-Q75 T_GM AUROC: "
        f"{point['common_q75']['T_GM']:.4f}",
        f"- History-matched-Q75 T_GM AUROC: "
        f"{point['history_matched_q75']['T_GM']:.4f} "
        f"(95% CI {matched_ci[0]:.4f}–{matched_ci[1]:.4f})",
        f"- History minus common T_GM CI: "
        f"{delta_ci[0]:.4f}–{delta_ci[1]:.4f}",
        f"- Approximate history sensitivity survived: "
        f"{gate['approximate_codec_history_survives']}",
        "",
        "This analysis was frozen after the pooled primary result was "
        "known. It is an exploratory mechanism sensitivity, not an "
        "independent confirmation.",
    ]
    (args.output / "report.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
