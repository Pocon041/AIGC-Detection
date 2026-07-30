from __future__ import annotations

import json
from pathlib import Path

from cyclo_pilot.csd import sha256


def main() -> None:
    source_path = Path("outputs/cise_p1/chameleon_manifest.json")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not source["selection_before_scores"]:
        raise RuntimeError("CISE-P1 selection was not score-blind")
    e0_protocol = Path("crpt_e0_protocol.json")
    real_gate = Path("outputs/crpt_e0_real_gate")
    payload = {
        "selection_before_scores": True,
        "selection_uses_labels_only_for_stratified_counts": True,
        "protocol_sha256": sha256(e0_protocol),
        "real_gate_hashes": {
            "metrics": sha256(real_gate / "metrics.json"),
            "reference": sha256(real_gate / "reference.npz"),
            "frozen_reference": sha256(
                real_gate / "frozen_reference.json"
            ),
        },
        "eligible_counts": source["candidate_file_counts"],
        "real_test": source["real_test"],
        "fake_test": source["fake_test"],
        "audit": {
            "source_cise_manifest": str(source_path),
            "source_cise_manifest_sha256": sha256(source_path),
            "selected_unique_content_hash_count": source["audit"][
                "selected_unique_content_count"
            ],
            "scores_read_during_original_selection": source["audit"][
                "scores_read_during_selection"
            ],
            "e0_baseline_scores_read_before_adapter": 0,
            "note": (
                "The image identities were selected for the frozen CISE-P1 "
                "confirmation before either CISE-P1 or E0 scores were read."
            ),
        },
    }
    output = Path(
        "outputs/cise_p1_e0_baseline/manifest.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "manifest": str(output),
                "sha256": sha256(output),
                "real": len(payload["real_test"]),
                "fake": len(payload["fake_test"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
