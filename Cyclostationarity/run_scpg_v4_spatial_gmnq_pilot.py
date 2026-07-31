from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from cyclo_pilot.codec_match import common_jpeg_luma
from cyclo_pilot.crw import load_full_predictor
from cyclo_pilot.csd import CSDPatchConfig, swt_subbands
from run_scpg_v4_deep_gmnq_pilot import (
    GENERATORS,
    balanced_weights,
    fit_logistic,
    gmnq_array,
    group_name,
    internal_split,
    labels,
    macro_metrics,
    model_factory,
    predict_neural,
    robust_score_scale,
    select_around_1500,
    set_seed,
    token_array,
)


ROOT = Path("outputs/scpg_v4_spatial_gmnq_pilot_1p5k")
CACHE = ROOT / "p16_gain_maps.npz"
TRAIN_CSV = Path("outputs/scpg_v4_1k_genimage/train_features.csv")
VALIDATION_CSV = Path("outputs/scpg_v4_1k_genimage/validation_scores.csv")
PREDICTOR = Path(
    "outputs/csd_full_v4_imagenet_1k/full_map_predictor_checkpoint.pt"
)
SCALAR_DEEP_ROOT = Path("outputs/scpg_v4_deep_gmnq_pilot_1p5k")
SEED = 2026073123
PATCH = 16
BOUND = 1.5


def patch_mean(values: np.ndarray) -> np.ndarray:
    n, bands, height, width = values.shape
    if height % PATCH or width % PATCH:
        raise ValueError(f"Map {height}x{width} is not divisible by {PATCH}")
    return values.reshape(
        n,
        bands,
        height // PATCH,
        PATCH,
        width // PATCH,
        PATCH,
    ).mean(axis=(3, 5))


def extract_maps(
    paths: list[Path], device: torch.device, chunk_size: int = 4
) -> np.ndarray:
    model, checkpoint = load_full_predictor(PREDICTOR, device)
    config = CSDPatchConfig(
        resolution=256, wavelet="sym4", levels=3, norm=True
    )
    expected = tuple(checkpoint["subband_names"])
    raw_mean = model.target_mean.detach().cpu().numpy().astype(np.float64)
    raw_scale = model.target_scale.detach().cpu().numpy().astype(np.float64)
    output: list[np.ndarray] = []
    for start in range(0, len(paths), chunk_size):
        chunk = paths[start : start + chunk_size]
        contexts, targets = [], []
        for path in chunk:
            luma = common_jpeg_luma(path, 256, 75, 2)
            bands = swt_subbands(luma, config)
            if tuple(row[0] for row in bands) != expected:
                raise RuntimeError("Checkpoint and SWT subband order differ")
            contexts.extend(row[1] for row in bands)
            targets.extend(row[2] for row in bands)
        context_tensor = torch.from_numpy(
            np.stack(contexts).astype(np.float32)[:, None]
        ).to(device)
        subbands = torch.arange(9, device=device).repeat(len(chunk))
        with torch.inference_mode():
            mean, scale = model(context_tensor, subbands)
        mean_np = mean.float().cpu().numpy().reshape(len(chunk), 9, 256, 256)
        scale_np = scale.float().cpu().numpy().reshape(len(chunk), 9, 256, 256)
        target_np = np.stack(targets).reshape(len(chunk), 9, 256, 256)
        crop = np.s_[:, :, 32:-32, 32:-32]
        mean_np = mean_np[crop].astype(np.float64)
        scale_np = scale_np[crop].astype(np.float64)
        target_np = target_np[crop].astype(np.float64)
        cond_error = target_np - mean_np
        uncond_error = target_np - raw_mean[None, :, None, None]
        cond_energy = patch_mean(cond_error**2)
        uncond_energy = patch_mean(uncond_error**2)
        mse_gain = np.log((cond_energy + 1e-8) / (uncond_energy + 1e-8))
        pixel_nll_gain = 0.5 * (
            (cond_error / scale_np) ** 2
            + 2.0 * np.log(scale_np)
            - (uncond_error / raw_scale[None, :, None, None]) ** 2
            - 2.0 * np.log(raw_scale[None, :, None, None])
        )
        nll_gain = patch_mean(pixel_nll_gain)
        maps = np.concatenate((mse_gain, nll_gain), axis=1).astype(np.float32)
        if not np.all(np.isfinite(maps)):
            raise FloatingPointError(f"Non-finite local gain near {chunk[0]}")
        output.append(maps)
        if start == 0 or (start + len(chunk)) % 64 == 0:
            print(f"maps {start + len(chunk)}/{len(paths)}", flush=True)
    return np.concatenate(output, axis=0)


def load_or_extract(paths: list[Path], device: torch.device) -> np.ndarray:
    expected = np.asarray([str(path) for path in paths])
    if CACHE.exists():
        saved = np.load(CACHE, allow_pickle=False)
        cached_paths = saved["paths"].astype(str)
        maps = saved["maps"].astype(np.float32)
        if np.array_equal(cached_paths, expected) and maps.shape == (
            len(paths),
            18,
            12,
            12,
        ):
            print(f"using cached maps: {maps.shape}", flush=True)
            return maps
        raise RuntimeError("Spatial cache exists but does not match requested paths")
    maps = extract_maps(paths, device)
    np.savez_compressed(CACHE, paths=expected, maps=maps)
    return maps


def map_reference(maps: np.ndarray, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    real = frame["label"].astype(str).str.casefold().eq("real").to_numpy()
    values = maps[real].transpose(1, 0, 2, 3).reshape(18, -1)
    center = np.median(values, axis=1).astype(np.float32)
    scale = (1.4826 * np.median(np.abs(values - center[:, None]), axis=1)).astype(
        np.float32
    )
    return center, np.maximum(scale, 1e-5)


def normalize_maps(
    maps: np.ndarray, center: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    standardized = (maps - center[None, :, None, None]) / scale[
        None, :, None, None
    ]
    return np.clip(standardized, -6.0, 6.0).astype(np.float32)


class SpatialBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=dilation,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.net(values)


class SpatialGMNQCorrection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(18, 24, 1)
        self.blocks = nn.Sequential(
            SpatialBlock(24, 1),
            SpatialBlock(24, 2),
            SpatialBlock(24, 4),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(48),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self, maps: torch.Tensor, base_score: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.blocks(self.stem(maps))
        pooled = torch.cat(
            (
                hidden.mean(dim=(2, 3)),
                hidden.std(dim=(2, 3), unbiased=False),
            ),
            dim=1,
        )
        correction = BOUND * torch.tanh(self.head(pooled)[:, 0])
        return base_score + correction, correction


def subset_maps(
    maps: np.ndarray, all_paths: list[str], frame: pd.DataFrame
) -> np.ndarray:
    index = {path.casefold(): row for row, path in enumerate(all_paths)}
    return maps[
        np.asarray([index[str(path).casefold()] for path in frame["path"]])
    ]


def base_scores(base_model, frame: pd.DataFrame) -> np.ndarray:
    return base_model.decision_function(gmnq_array(frame)).astype(np.float32)


def train_model(
    train: pd.DataFrame,
    train_maps: np.ndarray,
    dev: pd.DataFrame | None,
    dev_maps: np.ndarray | None,
    base_model,
    fixed_epochs: int | None,
    device: torch.device,
    seed: int,
) -> tuple[SpatialGMNQCorrection, int, dict[str, object]]:
    set_seed(seed)
    center, scale = map_reference(train_maps, train)
    train_x = torch.from_numpy(normalize_maps(train_maps, center, scale)).to(device)
    raw_base = base_scores(base_model, train)
    train_real = train["label"].astype(str).str.casefold().eq("real").to_numpy()
    base_center, base_scale = robust_score_scale(raw_base[train_real])
    train_base = torch.from_numpy((raw_base - base_center) / base_scale).to(device)
    target = torch.from_numpy(labels(train)).to(device)
    weights = balanced_weights(train).astype(np.float32)
    weights /= weights.sum()
    weight = torch.from_numpy(weights).to(device)
    groups = np.asarray(group_name(train), dtype=str)
    real_mask = torch.as_tensor(groups == "real", device=device)
    fake_masks = [
        torch.as_tensor(groups == generator, device=device)
        for generator in GENERATORS
    ]
    model = SpatialGMNQCorrection().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    max_epochs = fixed_epochs or 45
    best_state, best_epoch, best_selection = None, -1, -math.inf
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        score, correction = model(train_x, train_base)
        bce = torch.sum(
            F.binary_cross_entropy_with_logits(score, target, reduction="none")
            * weight
        )
        rank = torch.stack(
            [
                F.softplus(
                    0.5 - score[mask, None] + score[real_mask][None, :]
                ).mean()
                for mask in fake_masks
            ]
        ).mean()
        loss = rank + 0.25 * bce + 1e-3 * correction.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        row = {"epoch": epoch, "loss": float(loss.detach().cpu())}
        if dev is not None and dev_maps is not None:
            dev_x = torch.from_numpy(normalize_maps(dev_maps, center, scale)).to(device)
            dev_base_np = (base_scores(base_model, dev) - base_center) / base_scale
            model.eval()
            with torch.inference_mode():
                dev_score, _ = model(
                    dev_x, torch.from_numpy(dev_base_np).to(device)
                )
            metric = macro_metrics(dev, dev_score.float().cpu().numpy())
            aucs = [value["auroc"] for value in metric["by_generator"].values()]
            selection = float(metric["macro_auroc"] - 0.25 * np.std(aucs))
            row.update(
                macro_auroc=float(metric["macro_auroc"]),
                minimum_auroc=float(metric["minimum_generator_auroc"]),
                selection=selection,
            )
            if selection > best_selection + 1e-5:
                best_selection = selection
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if epoch == 1 or epoch % 5 == 0:
                print(json.dumps(row), flush=True)
            if epoch >= 12 and stale >= 8:
                break
        history.append(row)
    if dev is not None:
        if best_state is None:
            raise RuntimeError("No spatial checkpoint")
        model.load_state_dict(best_state)
    else:
        best_epoch = max_epochs
    audit = {
        "map_center": center.tolist(),
        "map_scale": scale.tolist(),
        "base_center": base_center,
        "base_scale": base_scale,
        "history": history,
    }
    return model.eval(), best_epoch, audit


def score_model(
    model: SpatialGMNQCorrection,
    frame: pd.DataFrame,
    maps: np.ndarray,
    base_model,
    audit: dict[str, object],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    x = normalize_maps(
        maps,
        np.asarray(audit["map_center"], dtype=np.float32),
        np.asarray(audit["map_scale"], dtype=np.float32),
    )
    base = (base_scores(base_model, frame) - float(audit["base_center"])) / float(
        audit["base_scale"]
    )
    model.eval()
    with torch.inference_mode():
        score, correction = model(
            torch.from_numpy(x).to(device), torch.from_numpy(base).to(device)
        )
    return score.float().cpu().numpy(), correction.float().cpu().numpy()


def scalar_fusion_scores(
    selected: pd.DataFrame, validation: pd.DataFrame, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = torch.load(
        SCALAR_DEEP_ROOT / "deep_gmnq_checkpoint.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = model_factory(checkpoint["architecture"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    logistic = fit_logistic(selected)
    metadata = json.loads(
        (SCALAR_DEEP_ROOT / "metrics.json").read_text(encoding="utf-8")
    )["score_calibration"]
    def calculate(frame: pd.DataFrame) -> np.ndarray:
        deep = predict_neural(model, token_array(frame), device, 128)
        linear = logistic.decision_function(gmnq_array(frame))
        return 0.5 * (
            (deep - metadata["deep_real_center"]) / metadata["deep_real_scale"]
            + (linear - metadata["logistic_real_center"])
            / metadata["logistic_real_scale"]
        )
    return calculate(selected), calculate(validation)


def main() -> None:
    started = time.perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = pd.read_csv(TRAIN_CSV)
    validation = pd.read_csv(VALIDATION_CSV)
    selected = select_around_1500(source, 207, SEED)
    all_frame = pd.concat((selected, validation), ignore_index=True)
    all_paths = all_frame["path"].astype(str).tolist()
    if len({path.casefold() for path in all_paths}) != len(all_paths):
        raise RuntimeError("Spatial train and validation paths overlap")
    all_maps = load_or_extract([Path(path) for path in all_paths], device)
    selected_maps = all_maps[: len(selected)]
    validation_maps = all_maps[len(selected) :]
    inner_train, inner_dev = internal_split(selected, 0.2, SEED + 1)
    inner_train_maps = subset_maps(selected_maps, all_paths[: len(selected)], inner_train)
    inner_dev_maps = subset_maps(selected_maps, all_paths[: len(selected)], inner_dev)
    inner_base = fit_logistic(inner_train)
    inner_model, best_epoch, inner_audit = train_model(
        inner_train,
        inner_train_maps,
        inner_dev,
        inner_dev_maps,
        inner_base,
        None,
        device,
        SEED + 400,
    )
    inner_score, _ = score_model(
        inner_model, inner_dev, inner_dev_maps, inner_base, inner_audit, device
    )
    final_base = fit_logistic(selected)
    final_model, _, final_audit = train_model(
        selected,
        selected_maps,
        None,
        None,
        final_base,
        best_epoch,
        device,
        SEED + 500,
    )
    spatial_score, correction = score_model(
        final_model,
        validation,
        validation_maps,
        final_base,
        final_audit,
        device,
    )
    linear_score = final_base.decision_function(gmnq_array(validation))
    selected_scalar, validation_scalar = scalar_fusion_scores(
        selected, validation, device
    )
    train_spatial, _ = score_model(
        final_model, selected, selected_maps, final_base, final_audit, device
    )
    real = selected["label"].eq("real").to_numpy()
    spatial_center, spatial_scale = robust_score_scale(train_spatial[real])
    scalar_center, scalar_scale = robust_score_scale(selected_scalar[real])
    combined_score = 0.5 * (
        (spatial_score - spatial_center) / spatial_scale
        + (validation_scalar - scalar_center) / scalar_scale
    )
    scores = validation[["path", "label", "generator"]].copy()
    scores["spatial_gmnq"] = spatial_score
    scores["spatial_correction"] = correction
    scores["linear_gmnq_1498"] = linear_score
    scores["scalar_deep_linear"] = validation_scalar
    scores["spatial_scalar_fusion"] = combined_score
    scores["existing_scpg_global"] = validation["SCPG_global"]
    scores.to_csv(ROOT / "validation_scores.csv", index=False)
    results = {
        "spatial_gmnq": macro_metrics(validation, spatial_score),
        "linear_gmnq_1498": macro_metrics(validation, linear_score),
        "scalar_deep_linear": macro_metrics(validation, validation_scalar),
        "spatial_scalar_fusion": macro_metrics(validation, combined_score),
        "existing_scpg_global": macro_metrics(
            validation, validation["SCPG_global"].to_numpy()
        ),
    }
    payload = {
        "status": "exploratory_quick_pilot",
        "device": str(device),
        "training_count": len(selected),
        "validation_count": len(validation),
        "map_shape": list(all_maps.shape[1:]),
        "selected_epoch": best_epoch,
        "inner_dev": macro_metrics(inner_dev, inner_score),
        "external_validation": results,
        "correction_mean_absolute": float(np.mean(np.abs(correction))),
        "runtime_seconds": float(time.perf_counter() - started),
        "training_audit": final_audit,
    }
    (ROOT / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "model_state_dict": final_model.state_dict(),
            "selected_epoch": best_epoch,
            "training_count": len(selected),
            "map_shape": all_maps.shape[1:],
            "audit": final_audit,
        },
        ROOT / "spatial_gmnq_checkpoint.pt",
    )
    report = (
        "# SCPG-v4 spatial GMNQ quick pilot\n\n"
        f"- Training images: {len(selected)}\n"
        f"- Local map: 18 x 12 x 12\n"
        f"- Selected epoch: {best_epoch}\n"
        f"- Spatial GMNQ Macro-AUROC: {results['spatial_gmnq']['macro_auroc']:.4f}\n"
        f"- Scalar deep/linear Macro-AUROC: {results['scalar_deep_linear']['macro_auroc']:.4f}\n"
        f"- Spatial/scalar fusion Macro-AUROC: {results['spatial_scalar_fusion']['macro_auroc']:.4f}\n"
        f"- Existing SCPG global Macro-AUROC: {results['existing_scpg_global']['macro_auroc']:.4f}\n"
    )
    (ROOT / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
