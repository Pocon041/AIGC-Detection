from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_cise_p3_confirmation as p3_confirm
import run_scpg_v2_genimage as global_v2
from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.conditional_spectral import ConditionalSpectralMLP
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json, sha256
from cyclo_pilot.innovation_spectrum import (
    extract_innovation_spectrum_features,
)


P3_PROTOCOL = Path("cise_p3_confirmation_protocol.json")
P5_MANIFEST = Path("outputs/cise_p5/chameleon_manifest.json")
P5_MANIFEST_SHA256 = (
    "6e7bd5fd42d65d3734dfd90c10794ac43f0333e39b5480f8fe5801151ecd6556"
)
OUTPUT = Path("outputs/cise_p3_on_p5_holdout")


def main() -> None:
    protocol = protocol_from_json(P3_PROTOCOL)
    p3_confirm.verify_parent(protocol)
    if sha256(P5_MANIFEST).lower() != P5_MANIFEST_SHA256:
        raise RuntimeError("P5 holdout manifest changed")
    manifest = json.loads(P5_MANIFEST.read_text(encoding="utf-8"))
    if manifest["audit"]["scores_read_during_selection"] != 0:
        raise RuntimeError("P5 holdout was not score-blind")
    rows = [
        {"path": str(row["path"]), "label": "real"}
        for row in manifest["real_test"]
    ]
    rows.extend(
        {"path": str(row["path"]), "label": "fake"}
        for row in manifest["fake_test"]
    )
    metadata = pd.DataFrame(rows)
    paths = metadata["path"].astype(str).tolist()
    parent = protocol["parent"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor_payload = torch.load(
        Path(str(parent["p3_conditional_predictor"])),
        map_location=device,
        weights_only=False,
    )
    conditional_model = ConditionalSpectralMLP().to(device)
    conditional_model.load_state_dict(predictor_payload["state_dict"])
    transforms = {
        name: np.asarray(value, dtype=np.float64)
        for name, value in predictor_payload["transforms"].items()
    }
    conditional_features = p3_confirm.extract_conditional_features(
        paths,
        resolution=256,
        workers=8,
        model=conditional_model,
        transforms=transforms,
        device=device,
    )
    with np.load(Path(str(parent["p3_projection"]))) as projection:
        z = np.clip(
            (
                conditional_features - projection["center"][None, :]
            )
            / projection["scale"][None, :],
            -8,
            8,
        )
        conditional_score = (
            z @ projection["weight"]
            - float(projection["score_center"])
        ) / float(projection["score_scale"])
        threshold = float(projection["fixed_threshold"])

    p1_protocol = protocol_from_json(
        Path(str(parent["p1_protocol"]))
    )
    p0_protocol = protocol_from_json(
        Path(str(p1_protocol["parent"]["p0_protocol"]))
    )
    d1_protocol = protocol_from_json(
        Path(str(p0_protocol["parent"]["crpt_d1_protocol"]))
    )
    d0_protocol = protocol_from_json(
        Path(str(d1_protocol["parent"]["d0_protocol"]))
    )
    wavelet = d0_protocol["wavelet"]
    wavelet_config = CSDPatchConfig(
        resolution=int(
            d1_protocol["preprocessing"]["input_resolution"]
        ),
        wavelet=str(wavelet["family"]),
        levels=int(wavelet["levels"]),
        norm=bool(wavelet["normalization"]),
    )
    full_predictor, checkpoint = load_full_predictor(
        Path(str(d1_protocol["parent"]["checkpoint"])), device
    )

    def q75_loader(path: Path, size: int) -> np.ndarray:
        return common_jpeg_luma(path, size, 75, 2)

    batch = extract_innovation_spectrum_features(
        paths=[Path(path) for path in paths],
        model=full_predictor,
        checkpoint=checkpoint,
        device=device,
        wavelet_config=wavelet_config,
        border=int(
            d1_protocol["preprocessing"]["excluded_border_pixels"]
        ),
        residual_clip=float(p0_protocol["operator"]["residual_clip"]),
        patch_size=int(p0_protocol["operator"]["patch_size"]),
        epsilon=1e-8,
        luma_loader=q75_loader,
    )
    if batch.paths != paths:
        raise RuntimeError("P3 external tail order changed")
    with np.load(Path(str(parent["p1_model"]))) as p1_model:
        names = [
            str(value) for value in p1_model["feature_names"].tolist()
        ]
        tail_index = names.index("spectrum_tail_minus_mid")
        tail = (
            -batch.features[:, tail_index]
            - float(p1_model["tail_center"])
        ) / float(p1_model["tail_scale"])
    score = np.logaddexp(conditional_score, tail) - math.log(2.0)
    scores = metadata.copy()
    scores["S_condlocal"] = conditional_score
    scores["S_tail"] = tail
    scores["S_P3"] = score
    real = scores[scores["label"] == "real"]
    fake = scores[scores["label"] == "fake"]

    def auc(column: str) -> float:
        return global_v2.auc(
            real[column].to_numpy(), fake[column].to_numpy()
        )

    real_score = real["S_P3"].to_numpy()
    fake_score = fake["S_P3"].to_numpy()
    p3_auc = auc("S_P3")
    ci = p3_confirm.bootstrap_auc(
        real_score,
        fake_score,
        replicates=5000,
        seed=20261214,
    )
    real_fpr = float(np.mean(real_score > threshold))
    fake_tpr = float(np.mean(fake_score > threshold))
    metrics = {
        "role": "post-P5-failure same-image audit of unchanged frozen P3",
        "p5_manifest_sha256": sha256(P5_MANIFEST),
        "p3_auroc": p3_auc,
        "p3_auroc_ci95": ci,
        "branch_auroc": {
            "S_condlocal": auc("S_condlocal"),
            "S_tail": auc("S_tail"),
        },
        "fixed_threshold": threshold,
        "real_fpr": real_fpr,
        "fake_tpr": fake_tpr,
        "balanced_accuracy": 0.5 * (1.0 - real_fpr + fake_tpr),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    score_path = OUTPUT / "scores.csv"
    scores.to_csv(score_path, index=False)
    metrics["scores_sha256"] = sha256(score_path)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
