from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import run_dmfa0 as dmfa
import run_dmfa2_highdim as dmfa2


def main() -> None:
    protocol = dmfa.read_protocol(Path("dmfa2_highdim_protocol.json"))
    dmfa.verify_parents(protocol)
    output = Path("outputs/dmfa2_real_geometry_audit")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = dmfa.read_real_metadata(Path(str(protocol["data"]["real_metadata"])))
    heldout = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    tokens = dmfa2.extract_tokens(
        heldout,
        int(protocol["preprocessing"]["resolution"]),
        8,
        "DMFA2 real geometry audit",
    )
    context, target, lengths = dmfa2.flatten(tokens)
    transform_file = np.load("outputs/dmfa2_highdim/transforms.npz")
    transforms = {name: transform_file[name] for name in transform_file.files}
    x, y = dmfa2.standardize(context, target, transforms)
    metrics = {}
    for item in protocol["model_candidates"]:
        spec = dmfa2.HDSpec(**item)
        if spec.rank == 0:
            continue
        checkpoint = torch.load(
            Path("outputs/dmfa2_highdim") / f"{spec.name}.pt",
            map_location=device,
            weights_only=True,
        )
        model = dmfa2.make_model(spec, protocol, device)
        model.load_state_dict(checkpoint["state_dict"])
        patch = dmfa2.score_arrays(model, x, y, device)
        image = dmfa.aggregate_images(patch, lengths)
        metrics[spec.name] = {
            "rank": spec.rank,
            "patch_eigengap_q10": float(np.quantile(patch["eigengap"], 0.10)),
            "patch_eigengap_median": float(np.median(patch["eigengap"])),
            "image_mean_eigengap_q10": float(np.quantile(image["eigengap_mean"], 0.10)),
            "image_mean_eigengap_median": float(np.median(image["eigengap_mean"])),
            "heldout_image_nll_mean": float(image["nll_mean"].mean()),
        }
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
