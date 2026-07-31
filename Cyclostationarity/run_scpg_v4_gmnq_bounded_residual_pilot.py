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

from run_scpg_v4_deep_gmnq_pilot import (
    GENERATORS,
    balanced_weights,
    fit_logistic,
    gmnq_array,
    internal_split,
    labels,
    macro_metrics,
    robust_score_scale,
    select_around_1500,
    set_seed,
    token_array,
)


ROOT = Path("outputs/scpg_v4_gmnq_bounded_residual_1p5k")
TRAIN_CSV = Path("outputs/scpg_v4_1k_genimage/train_features.csv")
VALIDATION_CSV = Path("outputs/scpg_v4_1k_genimage/validation_scores.csv")
SEED = 2026073123
ALPHA = 1.5
MAX_EPOCHS = 120
PATIENCE = 15


class BoundedGMNQCorrection(nn.Module):
    """Frozen linear GMNQ score plus a small, bounded nonlinear correction."""

    def __init__(self, coefficient: np.ndarray, intercept: float) -> None:
        super().__init__()
        self.register_buffer(
            "coefficient", torch.as_tensor(coefficient, dtype=torch.float32)
        )
        self.register_buffer(
            "intercept", torch.as_tensor(float(intercept), dtype=torch.float32)
        )
        self.correction = nn.Sequential(
            nn.LayerNorm(36),
            nn.Linear(36, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # The first optimization step starts exactly at the linear GMNQ model.
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        signed = tokens.reshape(tokens.shape[0], -1)
        features = torch.cat((signed, signed.square()), dim=1)
        base = features @ self.coefficient + self.intercept
        raw_correction = self.correction(features)[:, 0]
        correction = ALPHA * torch.tanh(raw_correction)
        return base + correction, base, correction


def predict(
    model: nn.Module, frame: pd.DataFrame, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = torch.from_numpy(token_array(frame)).to(device)
    model.eval()
    with torch.inference_mode():
        score, base, correction = model(values)
    return (
        score.float().cpu().numpy(),
        base.float().cpu().numpy(),
        correction.float().cpu().numpy(),
    )


def objective(
    model: BoundedGMNQCorrection,
    frame: pd.DataFrame,
    tokens: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    score, _, correction = model(tokens)
    bce = torch.sum(
        F.binary_cross_entropy_with_logits(score, target, reduction="none")
        * weight
    )
    groups = np.where(
        frame["label"].astype(str).str.casefold().eq("real"),
        "real",
        frame["generator"].astype(str),
    )
    real_mask = torch.as_tensor(groups == "real", device=score.device)
    rank_terms = []
    for generator in GENERATORS:
        fake_mask = torch.as_tensor(groups == generator, device=score.device)
        # Every generator receives the same weight, independent of group size.
        rank_terms.append(
            F.softplus(
                0.5 - score[fake_mask, None] + score[real_mask][None, :]
            ).mean()
        )
    rank = torch.stack(rank_terms).mean()
    penalty = correction.square().mean()
    loss = rank + 0.25 * bce + 1e-3 * penalty
    return loss, {
        "rank": float(rank.detach().cpu()),
        "bce": float(bce.detach().cpu()),
        "correction_rms": float(torch.sqrt(penalty).detach().cpu()),
    }


def train_correction(
    train: pd.DataFrame,
    dev: pd.DataFrame | None,
    base_model,
    epochs: int,
    device: torch.device,
    seed: int,
) -> tuple[BoundedGMNQCorrection, int, list[dict[str, float]]]:
    set_seed(seed)
    model = BoundedGMNQCorrection(
        base_model.coef_[0].astype(np.float32), float(base_model.intercept_[0])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.correction.parameters(), lr=1e-3, weight_decay=2e-3
    )
    train_tokens = torch.from_numpy(token_array(train)).to(device)
    train_target = torch.from_numpy(labels(train)).to(device)
    weights = balanced_weights(train).astype(np.float32)
    weights /= weights.sum()
    train_weight = torch.from_numpy(weights).to(device)
    best_selection = -math.inf
    best_epoch = -1
    best_state = None
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss, pieces = objective(
            model, train, train_tokens, train_target, train_weight
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.correction.parameters(), 5.0)
        optimizer.step()
        row = {"epoch": epoch, "loss": float(loss.detach().cpu()), **pieces}
        if dev is not None:
            dev_score, _, _ = predict(model, dev, device)
            metrics = macro_metrics(dev, dev_score)
            aucs = [
                float(value["auroc"])
                for value in metrics["by_generator"].values()
            ]
            selection = float(metrics["macro_auroc"] - 0.25 * np.std(aucs))
            row.update(
                macro_auroc=float(metrics["macro_auroc"]),
                minimum_auroc=float(metrics["minimum_generator_auroc"]),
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
            if epoch >= 15 and stale >= PATIENCE:
                break
        history.append(row)
    if dev is None:
        return model.eval(), epochs, history
    if best_state is None:
        raise RuntimeError("No bounded correction checkpoint")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, history


def main() -> None:
    started = time.perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = pd.read_csv(TRAIN_CSV)
    validation = pd.read_csv(VALIDATION_CSV)
    selected = select_around_1500(source, 207, SEED)
    inner_train, inner_dev = internal_split(selected, 0.2, SEED + 1)

    inner_logistic = fit_logistic(inner_train)
    inner_model, best_epoch, history = train_correction(
        inner_train,
        inner_dev,
        inner_logistic,
        MAX_EPOCHS,
        device,
        SEED + 77,
    )
    inner_score, inner_base, inner_delta = predict(inner_model, inner_dev, device)

    final_logistic = fit_logistic(selected)
    final_model, _, _ = train_correction(
        selected,
        None,
        final_logistic,
        best_epoch,
        device,
        SEED + 177,
    )
    score, base, correction = predict(final_model, validation, device)
    deep_csv = pd.read_csv(
        "outputs/scpg_v4_deep_gmnq_pilot_1p5k/validation_scores.csv"
    )
    if not np.array_equal(
        validation["path"].astype(str).to_numpy(),
        deep_csv["path"].astype(str).to_numpy(),
    ):
        raise RuntimeError("Validation order mismatch")

    scored = validation[["path", "label", "generator"]].copy()
    scored["bounded_residual_gmnq"] = score
    scored["linear_gmnq_1498"] = base
    scored["bounded_correction"] = correction
    scored["equal_deep_linear"] = deep_csv["equal_deep_logistic"]
    scored["existing_scpg_global"] = validation["SCPG_global"]
    scored.to_csv(ROOT / "validation_scores.csv", index=False)

    results = {
        "inner_dev": {
            "bounded_residual": macro_metrics(inner_dev, inner_score),
            "linear_base": macro_metrics(inner_dev, inner_base),
            "correction_abs_mean": float(np.mean(np.abs(inner_delta))),
        },
        "external_validation": {
            "bounded_residual_gmnq": macro_metrics(validation, score),
            "linear_gmnq_1498": macro_metrics(validation, base),
            "equal_deep_linear": macro_metrics(
                validation, deep_csv["equal_deep_logistic"].to_numpy()
            ),
            "existing_scpg_global": macro_metrics(
                validation, validation["SCPG_global"].to_numpy()
            ),
        },
        "correction_audit": {
            "mean": float(np.mean(correction)),
            "mean_absolute": float(np.mean(np.abs(correction))),
            "maximum_absolute": float(np.max(np.abs(correction))),
            "alpha_bound": ALPHA,
        },
        "training_count": int(len(selected)),
        "internal_train_count": int(len(inner_train)),
        "internal_dev_count": int(len(inner_dev)),
        "selected_epoch": int(best_epoch),
        "device": str(device),
        "runtime_seconds": float(time.perf_counter() - started),
        "status": "exploratory_quick_pilot",
        "history": history,
    }
    (ROOT / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            "model_state_dict": final_model.state_dict(),
            "selected_epoch": best_epoch,
            "alpha": ALPHA,
            "training_count": len(selected),
            "seed": SEED,
        },
        ROOT / "bounded_residual_checkpoint.pt",
    )
    external = results["external_validation"]
    report = (
        "# SCPG-v4 bounded residual GMNQ pilot\n\n"
        f"- Training images: {len(selected)}\n"
        f"- Selected epoch: {best_epoch}\n"
        f"- Bounded residual Macro-AUROC: "
        f"{external['bounded_residual_gmnq']['macro_auroc']:.4f}\n"
        f"- Linear 1.5K Macro-AUROC: "
        f"{external['linear_gmnq_1498']['macro_auroc']:.4f}\n"
        f"- Equal deep/linear Macro-AUROC: "
        f"{external['equal_deep_linear']['macro_auroc']:.4f}\n"
        f"- Existing SCPG global Macro-AUROC: "
        f"{external['existing_scpg_global']['macro_auroc']:.4f}\n"
    )
    (ROOT / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
