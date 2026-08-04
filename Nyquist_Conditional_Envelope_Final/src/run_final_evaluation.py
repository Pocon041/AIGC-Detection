"""Pilot joint Nyquist envelope with phase/higher-order innovation features."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import detector_core as curve
import detector_core as clustered
import spectral_helpers as spectral_v1
from cyclo_pilot.codec_match import center_crop_rgb, rgb_to_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, protocol_from_json
from cyclo_pilot.innovation_phase import extract_innovation_phase_features
from detector_core import fit_projection, z, balanced_weight, rows_by_path


def stable_subset(frame, columns, count, seed):
    pieces = []
    for _, group in frame.groupby(columns, sort=True, dropna=False):
        group = group.copy()
        group["_hash"] = group.path.astype(str).map(
            lambda path: hashlib.sha256(f"{seed}|{path.lower()}".encode()).hexdigest())
        pieces.append(group.sort_values("_hash").head(count).drop(columns="_hash"))
    return pd.concat(pieces, ignore_index=True)


def main():
    package_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=Path,
                        default=package_root.parent / "Cyclostationarity")
    parser.add_argument("--output", default="outputs/phase_innovation_curve_probe")
    parser.add_argument("--real-per-source", type=int, default=128)
    parser.add_argument("--test-per-group", type=int, default=128)
    parser.add_argument("--clusters", type=int, default=16)
    parser.add_argument("--drop-phase", action="store_true")
    parser.add_argument("--phase-kind", choices=("all", "moments", "skew", "kurtosis", "signed", "coherence"),
                        default="all")
    parser.add_argument("--extra-router-only", action="store_true")
    parser.add_argument("--extra-global-only", action="store_true")
    parser.add_argument("--base-router", action="store_true")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    os.chdir(args.workspace_root.resolve())
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)

    p0 = protocol_from_json(package_root / "config" / "cise_p0_protocol.json")
    d1 = protocol_from_json(package_root / "config" / "crpt_d1_protocol.json")
    d0 = protocol_from_json(package_root / "config" / "d0_protocol_v1.json")
    wave = d0["wavelet"]
    config = CSDPatchConfig(
        resolution=int(d1["preprocessing"]["input_resolution"]),
        wavelet=str(wave["family"]), levels=int(wave["levels"]),
        norm=bool(wave["normalization"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictor, checkpoint = load_full_predictor(
        package_root / "checkpoints" / "full_map_predictor_checkpoint.pt", device)
    operator = p0["operator"]
    border = int(d1["preprocessing"]["excluded_border_pixels"])

    def extract(name, paths, factor):
        cache = output / f"{name}_factor{factor}.npz"
        paths = np.asarray(list(map(str, paths)), dtype="U")
        if cache.exists():
            item = np.load(cache, allow_pickle=True)
            if np.array_equal(item["paths"].astype(str), paths):
                return item["features"], item["feature_names"].astype(str).tolist()
        def loader(path, size):
            crop, _, _ = center_crop_rgb(path, size)
            if factor > 1:
                crop = crop.resize((size // factor, size // factor), Image.Resampling.LANCZOS)
                crop = crop.resize((size, size), Image.Resampling.LANCZOS)
            return rgb_to_luma(spectral_v1.jpeg_roundtrip(crop))
        print(f"extract {name} factor{factor}: {len(paths)}", flush=True)
        batch = extract_innovation_phase_features(
            [Path(path) for path in paths], predictor, checkpoint, device, config,
            border, float(operator["residual_clip"]), int(operator["patch_size"]),
            extra_kind=args.phase_kind, luma_loader=loader)
        np.savez_compressed(cache, paths=np.asarray(batch.paths, dtype="U"),
                            features=batch.features,
                            feature_names=np.asarray(batch.feature_names, dtype="U"))
        return batch.features, list(batch.feature_names)

    real = pd.read_csv(
        "outputs/realonly_nyquist_surrogate/expanded_real_original_features.csv")
    real = real[real.path.map(lambda path: Path(str(path)).is_file())].reset_index(drop=True)
    real = stable_subset(real, "source", args.real_per_source, args.seed)
    wave_views, names = [], None
    for factor in (1, 2, 3, 4):
        values, current = extract("real", real.path, factor)
        wave_views.append(values); names = names or current
        if current != names: raise RuntimeError("phase feature names changed")
    wave_views = np.stack(wave_views, axis=1)
    kind = "none" if args.drop_phase else args.phase_kind
    extra = np.arange(247, len(names))
    if kind == "moments":
        extra = np.asarray([i for i in extra if names[i].startswith(
            ("residual_skewness", "residual_excess_kurtosis"))])
    elif kind == "skew":
        extra = np.asarray([i for i in extra if names[i].startswith(
            "residual_skewness")])
    elif kind == "kurtosis":
        extra = np.asarray([i for i in extra if names[i].startswith(
            "residual_excess_kurtosis")])
    elif kind == "signed":
        extra = np.asarray([i for i in extra if names[i].startswith(
            "signed_residual_correlation")])
    elif kind == "coherence":
        extra = np.asarray([i for i in extra if names[i].startswith(
            "phase_only_coherence")])
    elif kind == "none":
        extra = np.asarray([], dtype=int)
    phase_keep = np.concatenate([np.arange(247), extra]).astype(int)
    wave_views = wave_views[:, :, phase_keep]
    names = [names[i] for i in phase_keep]
    old = np.load("outputs/full_multiscale_real/paired_multiscale_features.npz",
                  allow_pickle=True)
    old_views = np.stack([old["original_values"], old["factor2"],
                          old["factor3"], old["factor4"]], axis=1)
    spectral = rows_by_path(real.path.astype(str).to_numpy(),
                            old["paths"].astype(str), old_views)
    views = np.concatenate([spectral, wave_views], axis=2)
    sources = real.source.astype(str).to_numpy()
    roles = np.asarray(["reference_fit"] * len(real))
    protocol = json.loads((package_root / "config" /
                           "realonly_nyquist_surrogate_protocol.json").read_text())
    projection = fit_projection(views[:, 0], views, sources, roles, protocol)
    stable_sign = np.sign(projection["weight"]).copy()
    if args.extra_router_only and len(projection["weight"]) > 292:
        projection["weight"][292:] = 0.0
    balanced_weight(projection)
    raw = z(views[:, 0], projection) @ projection["weight"]
    projection["score_center"], projection["score_scale"] = clustered.robust(raw)
    selected = projection["selected"]
    router_selected = selected.copy()
    if args.extra_global_only and len(router_selected) > 292:
        router_selected[292:] = False
    original = z(views[:, 0], projection)
    responses = {factor: (z(views[:, factor - 1], projection) - original)[:, router_selected]
                 for factor in (2, 3, 4)}
    routing_selected = router_selected.copy()
    if args.base_router and len(routing_selected) > 292:
        routing_selected[292:] = False
    routing_responses = {
        factor: (z(views[:, factor - 1], projection) - original)[:, routing_selected]
        for factor in (2, 3, 4)}
    n = len(real) / args.clusters
    shrinkage = n / (n + router_selected.sum())
    router = curve.BalancedCurveRouter().fit(
        original, responses, sources, router_selected,
        stable_sign[router_selected], args.seed,
        clusters=args.clusters, rank=3, expert_shrinkage=shrinkage,
        routing_responses=routing_responses)
    delta = {factor: (z(views[:, factor - 1], projection) - original) @
             projection["weight"] for factor in (2, 3, 4)}
    increment, midpoint = curve.curve_coordinates(delta[2], delta[3], delta[4])
    ic, iscale = clustered.robust(increment); mc, mscale = clustered.robust(midpoint)
    score_weights = np.array([0.7, 0.175, 0.0, 0.125])
    train_components = np.stack([
        (original @ projection["weight"] - projection["score_center"]) /
        projection["score_scale"],
        np.clip((increment - ic) / iscale, -8, 8),
        np.clip((midpoint - mc) / mscale, -8, 8),
        router.score(original, responses, routing_responses=routing_responses),
    ], axis=1)
    train_score = train_components @ score_weights
    threshold_real95 = float(np.quantile(train_score, 0.95))

    sets = {
        "genimage": pd.read_csv("outputs/cise_p3_dev/genimage_development_features.csv"),
        "chameleon_a": pd.read_csv("outputs/cise_p3_confirmation/scores.csv"),
        "chameleon_b": pd.read_csv("outputs/cise_p5_confirmation/scores.csv"),
    }
    report = {"status": "PHASE_INNOVATION_JOINT_REAL_ONLY_PILOT",
              "fit_fake_count": 0, "training_real_count": len(real),
              "clusters": args.clusters, "selected": int(selected.sum()),
              "selected_spectral": int(selected[:45].sum()),
              "selected_wavelet_base": int(selected[45:292].sum()),
              "selected_phase": int(selected[292:].sum()),
              "threshold_definition": "95th percentile of real-fit scores",
              "threshold_real95": threshold_real95, "datasets": {}}
    scored_sets = {}
    for name, frame in sets.items():
        frame = frame[frame.path.map(lambda path: Path(str(path)).is_file())].reset_index(drop=True)
        group = "generator" if name == "genimage" and "generator" in frame else "label"
        frame = stable_subset(frame, group, args.test_per_group, args.seed)
        wave_test = []
        for factor in (1, 2, 3, 4):
            wave_test.append(extract(name, frame.path, factor)[0])
        wave_test = np.stack(wave_test, axis=1)
        wave_test = wave_test[:, :, phase_keep]
        spectral_original = frame[spectral_v1.FEATURES].to_numpy(float)
        spectral_factors = []
        cache_name = name
        for factor in (2, 3, 4):
            item = np.load(
                f"outputs/testtime_paired_nyquist_p0/{cache_name}_factor{factor}.npz",
                allow_pickle=True)
            spectral_factors.append(rows_by_path(
                frame.path.astype(str).to_numpy(), item["paths"].astype(str),
                item["features"]))
        test_views = np.concatenate([
            np.stack([spectral_original, *spectral_factors], axis=1), wave_test], axis=2)
        test_original = z(test_views[:, 0], projection)
        test_responses = {
            factor: (z(test_views[:, factor - 1], projection) - test_original)[:, router_selected]
            for factor in (2, 3, 4)}
        test_routing_responses = {
            factor: (z(test_views[:, factor - 1], projection) - test_original)[:, routing_selected]
            for factor in (2, 3, 4)}
        test_delta = {
            factor: (z(test_views[:, factor - 1], projection) - test_original) @
            projection["weight"] for factor in (2, 3, 4)}
        test_increment, test_midpoint = curve.curve_coordinates(
            test_delta[2], test_delta[3], test_delta[4])
        components = np.stack([
            (test_original @ projection["weight"] - projection["score_center"]) /
            projection["score_scale"],
            np.clip((test_increment - ic) / iscale, -8, 8),
            np.clip((test_midpoint - mc) / mscale, -8, 8),
            router.score(test_original, test_responses,
                         routing_responses=test_routing_responses)], axis=1)
        score = components @ score_weights
        y = frame.label.astype(str).str.lower().isin(
            ("fake", "1", "ai")).astype(int).to_numpy()
        prediction = (score >= threshold_real95).astype(int)
        tpr = float(prediction[y == 1].mean())
        tnr = float((prediction[y == 0] == 0).mean())
        report["datasets"][name] = clustered.metrics(frame, score)
        report["datasets"][name].update({
            "balanced_accuracy_real95": 0.5 * (tpr + tnr),
            "tpr_real95": tpr,
            "tnr_real95": tnr,
        })
        scored = frame.copy()
        scored["target"] = y
        scored["anomaly_score"] = score
        scored["prediction_real95"] = prediction
        scored.to_csv(output / f"scores_{name}_{kind}.csv", index=False)
        scored_sets[name] = scored
        print(name, json.dumps(report["datasets"][name]), flush=True)
    chameleon = pd.concat(
        [scored_sets["chameleon_a"], scored_sets["chameleon_b"]],
        ignore_index=True)
    chameleon_score = chameleon.anomaly_score.to_numpy(float)
    chameleon_y = chameleon.target.to_numpy(int)
    chameleon_prediction = chameleon.prediction_real95.to_numpy(int)
    chameleon_tpr = float(chameleon_prediction[chameleon_y == 1].mean())
    chameleon_tnr = float((chameleon_prediction[chameleon_y == 0] == 0).mean())
    report["datasets"]["chameleon_combined"] = clustered.metrics(
        chameleon, chameleon_score)
    report["datasets"]["chameleon_combined"].update({
        "balanced_accuracy_real95": 0.5 * (chameleon_tpr + chameleon_tnr),
        "tpr_real95": chameleon_tpr,
        "tnr_real95": chameleon_tnr,
    })
    chameleon.to_csv(output / f"scores_chameleon_combined_{kind}.csv", index=False)
    stem = "base" if kind == "none" else f"phase_{kind}"
    if args.extra_router_only:
        stem += "_router_only"
    if args.extra_global_only:
        stem += "_global_only"
    if args.base_router:
        stem += "_base_router"
    np.savez_compressed(output / f"projection_{stem}.npz", **projection,
                        feature_names=np.asarray(
                            [*spectral_v1.FEATURES, *names], dtype="U"))
    (output / f"metrics_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "selected", "selected_spectral", "selected_wavelet_base", "selected_phase")}),
        flush=True)


if __name__ == "__main__":
    main()
