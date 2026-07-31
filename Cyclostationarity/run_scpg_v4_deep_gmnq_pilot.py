from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


SUBBANDS = (
    "j1_D",
    "j1_H",
    "j1_V",
    "j2_D",
    "j2_H",
    "j2_V",
    "j3_D",
    "j3_H",
    "j3_V",
)
GENERATORS = ("vqdm", "sdv5", "wukong", "adm", "glide", "midjourney")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast 1.5K-sample deep head pilot for SCPG-v4 GMNQ."
    )
    parser.add_argument(
        "--train-features",
        type=Path,
        default=Path("outputs/scpg_v4_1k_genimage/train_features.csv"),
    )
    parser.add_argument(
        "--validation-features",
        type=Path,
        default=Path("outputs/scpg_v4_1k_genimage/validation_scores.csv"),
    )
    parser.add_argument(
        "--confirmation-features",
        type=Path,
        default=Path("outputs/scpg_v4_genimage_confirmation/scores.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/scpg_v4_deep_gmnq_pilot_1p5k"),
    )
    parser.add_argument("--fake-per-generator", type=int, default=207)
    parser.add_argument("--internal-dev-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026073123)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(
        f"{seed}|{value.lower()}".encode("utf-8")
    ).hexdigest()


def group_name(frame: pd.DataFrame) -> pd.Series:
    return np.where(
        frame["label"].astype(str).str.casefold().eq("real"),
        "real",
        frame["generator"].astype(str),
    )


def select_around_1500(
    frame: pd.DataFrame, fake_per_generator: int, seed: int
) -> pd.DataFrame:
    selected = []
    groups = frame.assign(_group=group_name(frame)).groupby("_group", sort=True)
    expected_groups = {"real", *GENERATORS}
    if set(groups.groups) != expected_groups:
        raise RuntimeError("Unexpected SCPG training groups")
    for name, group in groups:
        count = len(group) if name == "real" else int(fake_per_generator)
        values = group.copy()
        values["_selection_key"] = values["path"].astype(str).map(
            lambda path: stable_key(seed, path)
        )
        if len(values) < count:
            raise RuntimeError(f"Only {len(values)} rows for {name}, need {count}")
        selected.append(
            values.sort_values("_selection_key").head(count).drop(
                columns="_selection_key"
            )
        )
    result = pd.concat(selected, ignore_index=True).drop(columns="_group")
    if result["path"].astype(str).str.casefold().duplicated().any():
        raise RuntimeError("Selected training paths are not unique")
    return result


def internal_split(
    frame: pd.DataFrame, dev_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_parts, dev_parts = [], []
    grouped = frame.assign(_group=group_name(frame)).groupby("_group", sort=True)
    for _, group in grouped:
        values = group.copy()
        values["_split_key"] = values["path"].astype(str).map(
            lambda path: stable_key(seed, path)
        )
        values = values.sort_values("_split_key").drop(columns="_split_key")
        dev_count = max(1, int(round(len(values) * dev_fraction)))
        dev_parts.append(values.iloc[:dev_count])
        train_parts.append(values.iloc[dev_count:])
    train = pd.concat(train_parts, ignore_index=True).drop(columns="_group")
    dev = pd.concat(dev_parts, ignore_index=True).drop(columns="_group")
    if set(train["path"].str.casefold()) & set(dev["path"].str.casefold()):
        raise RuntimeError("Internal train/dev path overlap")
    return train, dev


def token_array(frame: pd.DataFrame, clip: float = 12.0) -> np.ndarray:
    rows = []
    for band in SUBBANDS:
        rows.append(
            frame[[f"gm_{band}", f"nll_{band}"]].to_numpy(np.float32)
        )
    values = np.stack(rows, axis=1)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Non-finite GMN token")
    return np.clip(values, -clip, clip)


def gmnq_array(frame: pd.DataFrame) -> np.ndarray:
    tokens = token_array(frame)
    signed = tokens.reshape(len(tokens), -1)
    return np.concatenate((signed, signed * signed), axis=1)


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame["label"].astype(str).str.casefold().eq("fake").astype(np.float32).to_numpy()


def balanced_weights(frame: pd.DataFrame) -> np.ndarray:
    groups = group_name(frame)
    output = np.empty(len(frame), dtype=np.float64)
    real = groups == "real"
    output[real] = 0.5 / max(int(np.sum(real)), 1)
    for generator in GENERATORS:
        selected = groups == generator
        output[selected] = 0.5 / len(GENERATORS) / max(int(np.sum(selected)), 1)
    return output


class ResidualMLPBlock(nn.Module):
    def __init__(self, dimension: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, dimension * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dimension * 2, dimension),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.block(values)


class GMNQResidualMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(36, 96), nn.LayerNorm(96), nn.SiLU()
        )
        self.blocks = nn.Sequential(
            ResidualMLPBlock(96, 0.15),
            ResidualMLPBlock(96, 0.15),
        )
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        signed = tokens.reshape(tokens.shape[0], -1)
        gmnq = torch.cat((signed, signed.square()), dim=1)
        return self.head(self.blocks(self.input(gmnq)))[:, 0]


class GMNQTokenTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dimension = 48
        self.projection = nn.Sequential(
            nn.Linear(7, dimension), nn.LayerNorm(dimension), nn.SiLU()
        )
        self.band_embedding = nn.Parameter(torch.zeros(1, 9, dimension))
        self.cls = nn.Parameter(torch.zeros(1, 1, dimension))
        layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=4,
            dim_feedforward=128,
            dropout=0.12,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 1),
        )
        nn.init.normal_(self.band_embedding, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        gm, nll = tokens[..., :1], tokens[..., 1:2]
        expanded = torch.cat(
            (tokens, tokens.square(), gm * nll, tokens.abs()), dim=2
        )
        embedded = self.projection(expanded) + self.band_embedding
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        encoded = self.encoder(torch.cat((cls, embedded), dim=1))
        return self.head(encoded[:, 0])[:, 0]


def model_factory(name: str) -> nn.Module:
    if name == "residual_mlp":
        return GMNQResidualMLP()
    if name == "token_transformer":
        return GMNQTokenTransformer()
    raise ValueError(name)


def macro_metrics(frame: pd.DataFrame, scores: np.ndarray) -> dict[str, object]:
    scored = frame[["path", "label", "generator"]].copy()
    scored["score"] = np.asarray(scores, dtype=np.float64)
    real = scored.loc[scored["label"].eq("real")]
    by_generator = {}
    for generator in GENERATORS:
        fake = scored.loc[
            scored["label"].eq("fake") & scored["generator"].eq(generator)
        ]
        pair = pd.concat((real, fake), ignore_index=True)
        target = pair["label"].eq("fake").astype(int).to_numpy()
        by_generator[generator] = {
            "auroc": float(roc_auc_score(target, pair["score"])),
            "average_precision": float(
                average_precision_score(target, pair["score"])
            ),
        }
    aucs = [row["auroc"] for row in by_generator.values()]
    aps = [row["average_precision"] for row in by_generator.values()]
    return {
        "macro_auroc": float(np.mean(aucs)),
        "macro_average_precision": float(np.mean(aps)),
        "minimum_generator_auroc": float(np.min(aucs)),
        "by_generator": by_generator,
    }


def predict_neural(
    model: nn.Module,
    values: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    rows = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(device)
            rows.append(model(batch).float().cpu().numpy())
    return np.concatenate(rows)


def make_loader(
    frame: pd.DataFrame,
    tokens: np.ndarray,
    batch_size: int,
    seed: int,
) -> DataLoader:
    weights = torch.as_tensor(balanced_weights(frame), dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=len(frame),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    dataset = TensorDataset(
        torch.from_numpy(tokens), torch.from_numpy(labels(frame))
    )
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=0)


def train_with_dev(
    name: str,
    train: pd.DataFrame,
    dev: pd.DataFrame,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
) -> tuple[nn.Module, int, list[dict[str, float]]]:
    set_seed(seed)
    model = model_factory(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-3)
    train_tokens, dev_tokens = token_array(train), token_array(dev)
    loader = make_loader(train, train_tokens, batch_size, seed)
    dev_target = labels(dev)
    best_score, best_epoch, best_state = -math.inf, -1, None
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch_tokens, batch_target in loader:
            batch_tokens = batch_tokens.to(device)
            batch_target = batch_target.to(device)
            # Tiny feature noise regularizes the heavy-tailed gain coordinates.
            noisy = batch_tokens + 0.015 * torch.randn_like(batch_tokens)
            logits = model(noisy)
            loss = F.binary_cross_entropy_with_logits(logits, batch_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scores = predict_neural(model, dev_tokens, device, batch_size)
        metrics = macro_metrics(dev, scores)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "macro_auroc": float(metrics["macro_auroc"]),
            "minimum_auroc": float(metrics["minimum_generator_auroc"]),
        }
        history.append(row)
        print(f"{name}: {json.dumps(row)}", flush=True)
        selection = row["macro_auroc"] + 0.05 * row["minimum_auroc"]
        if selection > best_score + 1e-5:
            best_score = selection
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch >= 10 and stale >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"No checkpoint for {name}")
    model.load_state_dict(best_state)
    return model, best_epoch, history


def fit_fixed_epochs(
    name: str,
    frame: pd.DataFrame,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> nn.Module:
    set_seed(seed)
    model = model_factory(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-3)
    tokens = token_array(frame)
    loader = make_loader(frame, tokens, batch_size, seed)
    for _ in range(epochs):
        model.train()
        for batch_tokens, batch_target in loader:
            batch_tokens = batch_tokens.to(device)
            batch_target = batch_target.to(device)
            noisy = batch_tokens + 0.015 * torch.randn_like(batch_tokens)
            loss = F.binary_cross_entropy_with_logits(model(noisy), batch_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()


def fit_logistic(train: pd.DataFrame) -> LogisticRegression:
    weights = balanced_weights(train) * len(train)
    return LogisticRegression(
        C=0.1,
        penalty="l2",
        solver="lbfgs",
        max_iter=5000,
        random_state=0,
    ).fit(gmnq_array(train), labels(train).astype(np.int64), sample_weight=weights)


def robust_score_scale(scores: np.ndarray) -> tuple[float, float]:
    center = float(np.median(scores))
    scale = float(1.4826 * np.median(np.abs(scores - center)))
    return center, max(scale, 1e-6)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_train = pd.read_csv(args.train_features)
    external = pd.read_csv(args.validation_features)
    if set(source_train["path"].str.casefold()) & set(external["path"].str.casefold()):
        raise RuntimeError("SCPG train/external validation path overlap")
    selected = select_around_1500(
        source_train, args.fake_per_generator, args.seed
    )
    internal_train, internal_dev = internal_split(
        selected, args.internal_dev_fraction, args.seed + 1
    )
    selected[["path", "label", "generator"]].to_csv(
        args.output / "selected_1498_manifest.csv", index=False
    )
    candidates = {}
    for offset, name in enumerate(("residual_mlp", "token_transformer")):
        model, best_epoch, history = train_with_dev(
            name,
            internal_train,
            internal_dev,
            device,
            args.epochs,
            args.patience,
            args.batch_size,
            args.seed + 100 * offset,
        )
        dev_scores = predict_neural(
            model, token_array(internal_dev), device, args.batch_size
        )
        candidates[name] = {
            "best_epoch": best_epoch,
            "dev": macro_metrics(internal_dev, dev_scores),
            "history": history,
        }
    logistic_internal = fit_logistic(internal_train)
    logistic_dev_scores = logistic_internal.decision_function(
        gmnq_array(internal_dev)
    )
    logistic_dev = macro_metrics(internal_dev, logistic_dev_scores)
    selected_name = max(
        candidates,
        key=lambda name: (
            candidates[name]["dev"]["macro_auroc"],
            candidates[name]["dev"]["minimum_generator_auroc"],
        ),
    )
    selected_epoch = int(candidates[selected_name]["best_epoch"])
    print(
        f"Selected {selected_name} at epoch {selected_epoch}; refitting on "
        f"all {len(selected)} images",
        flush=True,
    )
    final_model = fit_fixed_epochs(
        selected_name,
        selected,
        device,
        selected_epoch,
        args.batch_size,
        args.seed + 1000,
    )
    final_logistic = fit_logistic(selected)
    external_tokens = token_array(external)
    deep_scores = predict_neural(
        final_model, external_tokens, device, args.batch_size
    )
    logistic_scores = final_logistic.decision_function(gmnq_array(external))
    # Fixed equal fusion after standardizing both scores on the 256 training reals.
    selected_real = selected.loc[selected["label"].eq("real")]
    train_deep = predict_neural(
        final_model, token_array(selected_real), device, args.batch_size
    )
    train_logistic = final_logistic.decision_function(gmnq_array(selected_real))
    deep_center, deep_scale = robust_score_scale(train_deep)
    log_center, log_scale = robust_score_scale(train_logistic)
    fusion = 0.5 * (
        (deep_scores - deep_center) / deep_scale
        + (logistic_scores - log_center) / log_scale
    )
    existing = external["SCPG_global"].to_numpy(np.float64)
    external_scores = external[["path", "label", "generator"]].copy()
    external_scores["deep_gmnq"] = deep_scores
    external_scores["logistic_gmnq_1498"] = logistic_scores
    external_scores["equal_deep_logistic"] = fusion
    external_scores["existing_scpg_global"] = existing
    external_scores.to_csv(args.output / "validation_scores.csv", index=False)
    results = {
        "deep_gmnq": macro_metrics(external, deep_scores),
        "logistic_gmnq_1498": macro_metrics(external, logistic_scores),
        "equal_deep_logistic": macro_metrics(external, fusion),
        "existing_scpg_global": macro_metrics(external, existing),
    }
    confirmation_results = None
    if args.confirmation_features.exists():
        confirmation = pd.read_csv(args.confirmation_features)
        confirmation_deep = predict_neural(
            final_model, token_array(confirmation), device, args.batch_size
        )
        confirmation_logistic = final_logistic.decision_function(
            gmnq_array(confirmation)
        )
        confirmation_fusion = 0.5 * (
            (confirmation_deep - deep_center) / deep_scale
            + (confirmation_logistic - log_center) / log_scale
        )
        confirmation_scores = confirmation[
            ["path", "label", "generator"]
        ].copy()
        confirmation_scores["deep_gmnq"] = confirmation_deep
        confirmation_scores["logistic_gmnq_1498"] = confirmation_logistic
        confirmation_scores["equal_deep_logistic"] = confirmation_fusion
        confirmation_scores["existing_scpg_global"] = confirmation[
            "SCPG_global"
        ]
        confirmation_scores.to_csv(
            args.output / "confirmation_scores.csv", index=False
        )
        confirmation_results = {
            "deep_gmnq": macro_metrics(confirmation, confirmation_deep),
            "logistic_gmnq_1498": macro_metrics(
                confirmation, confirmation_logistic
            ),
            "equal_deep_logistic": macro_metrics(
                confirmation, confirmation_fusion
            ),
            "existing_scpg_global": macro_metrics(
                confirmation, confirmation["SCPG_global"].to_numpy()
            ),
        }
    torch.save(
        {
            "architecture": selected_name,
            "model_state_dict": final_model.state_dict(),
            "epochs": selected_epoch,
            "subbands": SUBBANDS,
            "clip": 12.0,
            "training_count": len(selected),
            "seed": args.seed,
        },
        args.output / "deep_gmnq_checkpoint.pt",
    )
    metrics = {
        "status": "exploratory_quick_pilot",
        "device": str(device),
        "runtime_seconds": time.perf_counter() - started,
        "training_count": len(selected),
        "group_counts": {
            f"{label}/{generator}": int(len(group))
            for (label, generator), group in selected.groupby(
                ["label", "generator"], sort=True
            )
        },
        "internal_train_count": len(internal_train),
        "internal_dev_count": len(internal_dev),
        "candidate_selection": candidates,
        "internal_logistic_baseline": logistic_dev,
        "selected_architecture": selected_name,
        "selected_epoch": selected_epoch,
        "score_calibration": {
            "deep_real_center": deep_center,
            "deep_real_scale": deep_scale,
            "logistic_real_center": log_center,
            "logistic_real_scale": log_scale,
        },
        "external_validation": results,
        "confirmation_validation": confirmation_results,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = (
        "# SCPG-v4 deep GMNQ quick pilot\n\n"
        f"- Training images: {len(selected)}\n"
        f"- Selected architecture: {selected_name}, epoch {selected_epoch}\n"
        f"- Deep GMNQ Macro-AUROC: {results['deep_gmnq']['macro_auroc']:.4f}\n"
        f"- Same-1.5K logistic Macro-AUROC: "
        f"{results['logistic_gmnq_1498']['macro_auroc']:.4f}\n"
        f"- Equal deep/logistic Macro-AUROC: "
        f"{results['equal_deep_logistic']['macro_auroc']:.4f}\n"
        f"- Existing SCPG-v4 GMNQ Macro-AUROC: "
        f"{results['existing_scpg_global']['macro_auroc']:.4f}\n"
        + (
            f"- Confirmation equal deep/logistic Macro-AUROC: "
            f"{confirmation_results['equal_deep_logistic']['macro_auroc']:.4f}\n"
            f"- Confirmation existing SCPG-v4 Macro-AUROC: "
            f"{confirmation_results['existing_scpg_global']['macro_auroc']:.4f}\n"
            if confirmation_results is not None
            else ""
        )
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
