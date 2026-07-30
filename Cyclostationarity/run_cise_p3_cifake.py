from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import run_cise_p3_on_p5_holdout as frozen_runner
from cyclo_pilot.csd import protocol_from_json, sha256


PROTOCOL = Path("cise_p3_cifake_protocol.json")
MANIFEST = Path("outputs/cise_p3_cifake/manifest.json")
MANIFEST_SHA256 = (
    "19ac990188f6d581c6a712baa0b5720c51052bbe42ca144d13ef68bf9dddb793"
)
OUTPUT = Path("outputs/cise_p3_cifake")


def main() -> None:
    protocol = protocol_from_json(PROTOCOL)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["protocol_sha256"] != sha256(PROTOCOL):
        raise RuntimeError("CIFAKE manifest and protocol differ")
    frozen_runner.P3_PROTOCOL = PROTOCOL
    frozen_runner.P5_MANIFEST = MANIFEST
    frozen_runner.P5_MANIFEST_SHA256 = MANIFEST_SHA256
    frozen_runner.OUTPUT = OUTPUT
    frozen_runner.main()

    metrics_path = OUTPUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    scores = pd.read_csv(OUTPUT / "scores.csv")
    real = scores[scores["label"] == "real"]["S_P3"].to_numpy()
    fake = scores[scores["label"] == "fake"]["S_P3"].to_numpy()
    labels = np.concatenate(
        (np.zeros(len(real)), np.ones(len(fake)))
    )
    combined = np.concatenate((real, fake))
    average_precision = float(
        average_precision_score(labels, combined)
    )
    gate_config = protocol["evaluation"]["stress_gates"]
    gates = {
        "auroc": metrics["p3_auroc"]
        > float(gate_config["auroc_above"]),
        "auroc_lower_ci": metrics["p3_auroc_ci95"][0]
        > float(gate_config["auroc_lower_ci_above"]),
        "fixed_threshold_real_fpr": metrics["real_fpr"]
        < float(gate_config["fixed_threshold_real_fpr_below"]),
    }
    metrics.update(
        {
            "role": "frozen P3 CIFAKE 32x32 extreme-resolution stress test",
            "verdict": "PASS" if all(gates.values()) else "FAIL",
            "all_stress_gates_passed": all(gates.values()),
            "average_precision": average_precision,
            "stress_gates": gates,
            "protocol_sha256": sha256(PROTOCOL),
            "manifest_sha256": sha256(MANIFEST),
            "source_resolution": [32, 32],
            "model_resolution": 256,
        }
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (OUTPUT / "report.md").write_text(
        "\n".join(
            [
                "# Frozen P3 on CIFAKE",
                "",
                f"- Verdict: **{metrics['verdict']}**",
                f"- AUROC: **{metrics['p3_auroc']:.4f}** "
                f"(95% CI {metrics['p3_auroc_ci95'][0]:.4f}–"
                f"{metrics['p3_auroc_ci95'][1]:.4f})",
                f"- Average precision: {average_precision:.4f}",
                f"- Conditional branch: "
                f"{metrics['branch_auroc']['S_condlocal']:.4f}",
                f"- Tail branch: "
                f"{metrics['branch_auroc']['S_tail']:.4f}",
                f"- Fixed-threshold real FPR: "
                f"{metrics['real_fpr']:.3%}",
                f"- Fixed-threshold fake TPR: "
                f"{metrics['fake_tpr']:.3%}",
                "",
                "CIFAKE images are 32x32 and are upsampled to the "
                "unchanged 256x256 P3 input. This is a resolution stress "
                "test, not natural-resolution open-world validation.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"P3 CIFAKE: {metrics['verdict']}; "
        f"AUC={metrics['p3_auroc']:.4f}; "
        f"FPR={metrics['real_fpr']:.3%}",
        flush=True,
    )


if __name__ == "__main__":
    main()
