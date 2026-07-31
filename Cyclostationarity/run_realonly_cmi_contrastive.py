from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

import run_dmfa0 as dmfa


class CompatibilityNet(nn.Module):
    def __init__(self, context_dim: int = 19, target_dim: int = 5) -> None:
        super().__init__()
        self.context = nn.Sequential(
            nn.Linear(context_dim, 64), nn.SiLU(), nn.Linear(64, 64)
        )
        self.target = nn.Sequential(
            nn.Linear(target_dim, 64), nn.SiLU(), nn.Linear(64, 64)
        )
        self.joint = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, context: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        left = self.context(context)
        right = self.target(target)
        features = torch.cat((left, right, left * right, torch.abs(left - right)), dim=-1)
        return self.joint(features).squeeze(-1)


def standardize(
    context: np.ndarray,
    target: np.ndarray,
    transforms: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(
        (context - transforms["context_center"][None, :])
        / transforms["context_scale"][None, :],
        -8,
        8,
    )
    y = (target - transforms["target_center"][None, :]) / transforms[
        "target_scale"
    ][None, :]
    return x.astype(np.float32), y.astype(np.float32)


def token_arrays(
    tokens: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]],
    transforms: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    context = np.stack([item[0] for item in tokens])
    target = np.stack([item[1] for item in tokens])
    shape = context.shape
    x, y = standardize(
        context.reshape(-1, shape[-1]), target.reshape(-1, target.shape[-1]), transforms
    )
    return x.reshape(shape), y.reshape(target.shape)


def shifted_target(target: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    images, patches, dimensions = target.shape
    base = torch.arange(patches, device=target.device)[None, :]
    index = (base + shifts[:, None]) % patches
    index = index[:, :, None].expand(images, patches, dimensions)
    return torch.gather(target, 1, index)


def validation_loss(
    model: CompatibilityNet,
    context: torch.Tensor,
    target: torch.Tensor,
    shift: int,
    batch_size: int = 32768,
) -> tuple[float, float, float]:
    negative = torch.roll(target, shifts=shift, dims=1)
    x = context.reshape(-1, context.shape[-1])
    positive_y = target.reshape(-1, target.shape[-1])
    negative_y = negative.reshape(-1, target.shape[-1])
    losses, positive_rows, negative_rows = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            positive = model(x[start:stop], positive_y[start:stop])
            negative_score = model(x[start:stop], negative_y[start:stop])
            loss = F.softplus(-positive).mean() + F.softplus(negative_score).mean()
            losses.append((float(loss), stop - start))
            positive_rows.append(positive.cpu().numpy())
            negative_rows.append(negative_score.cpu().numpy())
    positive_values = np.concatenate(positive_rows)
    negative_values = np.concatenate(negative_rows)
    labels = np.concatenate((np.ones(len(positive_values)), np.zeros(len(negative_values))))
    scores = np.concatenate((positive_values, negative_values))
    return (
        sum(value * count for value, count in losses) / sum(count for _, count in losses),
        float(roc_auc_score(labels, scores)),
        float(np.mean(positive_values) - np.mean(negative_values)),
    )


def train_model(
    train_arrays: tuple[np.ndarray, np.ndarray],
    validation_arrays: tuple[np.ndarray, np.ndarray],
    protocol: dict[str, object],
    device: torch.device,
) -> tuple[CompatibilityNet, list[dict[str, float]]]:
    config = protocol["compatibility_model"]
    model = CompatibilityNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    train_x = torch.from_numpy(train_arrays[0]).to(device)
    train_y = torch.from_numpy(train_arrays[1]).to(device)
    validation_x = torch.from_numpy(validation_arrays[0]).to(device)
    validation_y = torch.from_numpy(validation_arrays[1]).to(device)
    images, patches = train_x.shape[:2]
    batch_size = int(config["batch_size"])
    rng = np.random.default_rng(int(protocol["seed"]) + 11)
    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(int(config["maximum_epochs"])):
        model.train()
        shifts = torch.from_numpy(
            rng.integers(1, patches, size=images, dtype=np.int64)
        ).to(device)
        negative_y = shifted_target(train_y, shifts)
        flat_x = train_x.reshape(-1, train_x.shape[-1])
        flat_y = train_y.reshape(-1, train_y.shape[-1])
        flat_negative = negative_y.reshape(-1, negative_y.shape[-1])
        permutation = torch.randperm(len(flat_x), device=device)
        total, count = 0.0, 0
        for start in range(0, len(flat_x), batch_size):
            index = permutation[start : start + batch_size]
            positive = model(flat_x[index], flat_y[index])
            negative = model(flat_x[index], flat_negative[index])
            loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        val_loss, val_auc, val_margin = validation_loss(
            model,
            validation_x,
            validation_y,
            int(config["validation_shift"]),
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": total / count,
            "validation_loss": val_loss,
            "validation_pair_auroc": val_auc,
            "validation_logit_margin": val_margin,
        }
        history.append(row)
        print(
            f"  CMI epoch {epoch + 1:02d}: train={row['train_loss']:.5f} "
            f"val={val_loss:.5f} pairAUC={val_auc:.4f} margin={val_margin:.4f}",
            flush=True,
        )
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]):
                break
    if best_state is None:
        raise RuntimeError("No real-only CMI checkpoint")
    model.load_state_dict(best_state)
    return model, history


def image_scores(
    model: CompatibilityNet,
    arrays: tuple[np.ndarray, np.ndarray],
    shifts: list[int],
    device: torch.device,
    batch_size: int = 32768,
) -> pd.DataFrame:
    context = torch.from_numpy(arrays[0]).to(device)
    target = torch.from_numpy(arrays[1]).to(device)
    images, patches = context.shape[:2]
    flat_x = context.reshape(-1, context.shape[-1])
    flat_y = target.reshape(-1, target.shape[-1])
    model.eval()
    positive_rows = []
    with torch.no_grad():
        for start in range(0, len(flat_x), batch_size):
            positive_rows.append(
                model(flat_x[start : start + batch_size], flat_y[start : start + batch_size])
                .cpu()
                .numpy()
            )
    positive = np.concatenate(positive_rows).reshape(images, patches)
    negative_means = []
    for shift in shifts:
        shifted = torch.roll(target, shifts=shift, dims=1).reshape(-1, target.shape[-1])
        rows = []
        with torch.no_grad():
            for start in range(0, len(flat_x), batch_size):
                rows.append(
                    model(flat_x[start : start + batch_size], shifted[start : start + batch_size])
                    .cpu()
                    .numpy()
                )
        negative_means.append(np.concatenate(rows).reshape(images, patches).mean(axis=1))
    negative_mean = np.mean(np.stack(negative_means, axis=1), axis=1)
    positive_mean = positive.mean(axis=1)
    positive_q10 = np.quantile(positive, 0.10, axis=1)
    return pd.DataFrame(
        {
            "cmi_positive_mean": positive_mean,
            "cmi_positive_q10": positive_q10,
            "cmi_shuffled_mean": negative_mean,
            "cmi_margin": positive_mean - negative_mean,
        }
    )


def evaluate_metadata(
    metadata: pd.DataFrame,
    model: CompatibilityNet,
    transforms: dict[str, np.ndarray],
    shifts: list[int],
    device: torch.device,
    label: str,
) -> pd.DataFrame:
    tokens = dmfa.extract_tokens(metadata, 256, 8, label)
    arrays = token_arrays(tokens, transforms)
    return pd.concat(
        [metadata.reset_index(drop=True), image_scores(model, arrays, shifts, device)],
        axis=1,
    )


def robust_scalar(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


def add_detection_scores(
    frame: pd.DataFrame, calibration: dict[str, dict[str, float]]
) -> None:
    margin = calibration["margin"]
    positive = calibration["positive"]
    frame["S_cmi_margin_low"] = -(
        frame["cmi_margin"].to_numpy() - float(margin["center"])
    ) / float(margin["scale"])
    frame["S_cmi_positive_low"] = -(
        frame["cmi_positive_mean"].to_numpy() - float(positive["center"])
    ) / float(positive["scale"])


def verify_deferred(protocol: dict[str, object]) -> None:
    for parent in protocol["deferred_test_parents"]:
        if dmfa.sha256(Path(str(parent["path"]))).lower() != str(parent["sha256"]).lower():
            raise RuntimeError(f"Deferred test parent mismatch: {parent['path']}")


def auc(frame: pd.DataFrame, score: str) -> float:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(labels, frame[score]))


def binary_metrics(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, float]:
    labels = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy()
    decision = values > threshold
    real, fake = labels == 0, labels == 1
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "average_precision": float(average_precision_score(labels, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[frame["label"].eq("fake")].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    protocol_path = Path("realonly_cmi_contrastive_protocol.json")
    protocol = dmfa.read_protocol(protocol_path)
    dmfa.verify_parents(protocol)
    output = Path("outputs/realonly_cmi_contrastive")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = dmfa.read_real_metadata(Path(str(protocol["data"]["real_metadata"])))
    reference = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    pool = real.loc[real["role"].eq("threshold_calibration")].reset_index(drop=True)
    branch_fit, calibration_meta = stable_half(pool, seed)
    heldout = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    reference_tokens = dmfa.extract_tokens(reference, 256, 8, "CMI reference real")
    branch_tokens = dmfa.extract_tokens(branch_fit, 256, 8, "CMI validation real")
    ref_context = np.concatenate([item[0] for item in reference_tokens])
    ref_target = np.concatenate([item[1] for item in reference_tokens])
    target_center, target_scale = dmfa.robust_fit(ref_target)
    transforms = {
        "context_center": np.mean(ref_context, axis=0),
        "context_scale": np.maximum(np.std(ref_context, axis=0), 1e-6),
        "target_center": target_center,
        "target_scale": target_scale,
    }
    np.savez(output / "transforms.npz", **transforms)
    train_arrays = token_arrays(reference_tokens, transforms)
    validation_arrays = token_arrays(branch_tokens, transforms)
    model, history = train_model(train_arrays, validation_arrays, protocol, device)
    torch.save({"state_dict": model.state_dict()}, output / "compatibility_model.pt")
    final_val = validation_loss(
        model,
        torch.from_numpy(validation_arrays[0]).to(device),
        torch.from_numpy(validation_arrays[1]).to(device),
        int(protocol["compatibility_model"]["validation_shift"]),
    )
    pseudo_gate = bool(
        final_val[1] >= float(protocol["predictor_gate"]["pair_auroc_at_least"])
        and final_val[2] >= float(protocol["predictor_gate"]["logit_margin_at_least"])
    )
    if not pseudo_gate:
        metrics = {
            "passed": False,
            "fake_images_read": 0,
            "validation_loss": final_val[0],
            "pair_auroc": final_val[1],
            "margin": final_val[2],
        }
        (output / "real_only_metrics.json").write_text(json.dumps(metrics, indent=2))
        return
    shifts = [int(value) for value in protocol["score"]["inference_shifts"]]
    real_frames = {
        "branch_fit": pd.concat(
            [branch_fit.reset_index(drop=True), image_scores(model, validation_arrays, shifts, device)],
            axis=1,
        ),
        "calibration": evaluate_metadata(
            calibration_meta, model, transforms, shifts, device, "CMI calibration real"
        ),
        "heldout": evaluate_metadata(
            heldout, model, transforms, shifts, device, "CMI heldout real"
        ),
    }
    margin_center, margin_scale = robust_scalar(
        real_frames["branch_fit"]["cmi_margin"].to_numpy()
    )
    positive_center, positive_scale = robust_scalar(
        real_frames["branch_fit"]["cmi_positive_mean"].to_numpy()
    )
    score_calibration = {
        "margin": {"center": margin_center, "scale": margin_scale},
        "positive": {"center": positive_center, "scale": positive_scale},
    }
    for frame in real_frames.values():
        add_detection_scores(frame, score_calibration)
    primary = str(protocol["score"]["primary"])
    threshold, source_thresholds = dmfa.source_worst_threshold(
        real_frames["calibration"], primary, float(protocol["score"]["real_quantile"])
    )
    fpr = dmfa.real_fpr(real_frames["heldout"], primary, threshold)
    gate = protocol["real_only_gate"]
    passed = bool(
        fpr["overall"] <= float(gate["heldout_overall_fpr_at_most"])
        and max(fpr["by_source"].values())
        <= float(gate["heldout_each_source_fpr_at_most"])
    )
    real_metrics = {
        "protocol_sha256": dmfa.sha256(protocol_path),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "fake_images_read_before_gate": 0,
        "pseudo_pair_gate": {
            "passed": pseudo_gate,
            "validation_loss": final_val[0],
            "pair_auroc": final_val[1],
            "logit_margin": final_val[2],
        },
        "score_gate": {
            "passed": passed,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "score_calibration": score_calibration,
        "history": history,
    }
    with (output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    for name, frame in real_frames.items():
        frame.to_csv(output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics["score_gate"], indent=2), flush=True)
    if not passed:
        (output / "report.md").write_text(
            "# Real-only CMI contrastive\n\nReal score gate failed; no fake image was read.\n",
            encoding="utf-8",
        )
        return
    verify_deferred(protocol)
    test_meta = {
        "genimage": dmfa.read_test_metadata(
            Path(str(protocol["data"]["genimage_evaluation_metadata"])),
            "genimage",
            "evaluation",
        ),
        "chameleon_a": dmfa.read_test_metadata(
            Path(str(protocol["data"]["chameleon_block_a_metadata"])),
            "chameleon_a",
            "strict_zero_shot",
        ),
        "chameleon_b": dmfa.read_test_metadata(
            Path(str(protocol["data"]["chameleon_block_b_metadata"])),
            "chameleon_b",
            "strict_zero_shot",
        ),
    }
    test_frames = {}
    for name, metadata in test_meta.items():
        frame = evaluate_metadata(metadata, model, transforms, shifts, device, f"CMI {name}")
        add_detection_scores(frame, score_calibration)
        frame.to_csv(output / f"{name}_scores.csv", index=False)
        test_frames[name] = frame
    combined = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]], ignore_index=True
    )
    results: dict[str, object] = {"scores": {}}
    for score in ("S_cmi_margin_low", "S_cmi_positive_low"):
        score_threshold, _ = dmfa.source_worst_threshold(
            real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        results["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(real_frames["heldout"], score, score_threshold),
            "genimage": {
                **binary_metrics(test_frames["genimage"], score, score_threshold),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": binary_metrics(test_frames["chameleon_a"], score, score_threshold),
            "chameleon_b": binary_metrics(test_frames["chameleon_b"], score, score_threshold),
            "chameleon_combined": binary_metrics(combined, score, score_threshold),
        }
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    result = results["scores"][primary]
    report = (
        "# Real-only contrastive conditional-information result\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


def stable_half(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, second = [], []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_hash"] = group["path"].astype(str).map(
            lambda value: __import__("hashlib").sha256(
                f"{seed}|{value.lower()}".encode()
            ).hexdigest()
        )
        group = group.sort_values("_hash").drop(columns="_hash")
        midpoint = len(group) // 2
        first.append(group.iloc[:midpoint])
        second.append(group.iloc[midpoint:])
    return pd.concat(first, ignore_index=True), pd.concat(second, ignore_index=True)


if __name__ == "__main__":
    main()
