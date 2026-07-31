from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset

import run_dmfa0 as dmfa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen ImageNet backbone plus real-only global/local one-class detector."
    )
    parser.add_argument(
        "--protocol", type=Path, default=Path("realonly_visual_oc_protocol.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/realonly_visual_oc")
    )
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


class ImageDataset(Dataset):
    def __init__(self, paths: list[str], transform) -> None:
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            rgb = image.convert("RGB")
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=75, subsampling=2, optimize=False)
            buffer.seek(0)
            with Image.open(buffer) as normalized:
                return self.transform(normalized.convert("RGB"))


def stable_half(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    first, second = [], []
    for _, group in frame.groupby("source", sort=True):
        group = group.copy()
        group["_hash"] = group["path"].astype(str).map(
            lambda value: hashlib.sha256(f"{seed}|{value.lower()}".encode()).hexdigest()
        )
        group = group.sort_values("_hash").drop(columns="_hash")
        midpoint = len(group) // 2
        first.append(group.iloc[:midpoint])
        second.append(group.iloc[midpoint:])
    return pd.concat(first, ignore_index=True), pd.concat(second, ignore_index=True)


def extract_embeddings(
    metadata: pd.DataFrame,
    model: torch.nn.Module,
    transform,
    device: torch.device,
    batch_size: int,
    workers: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    dataset = ImageDataset(metadata["path"].astype(str).tolist(), transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    global_rows, local_rows = [], []
    model.eval()
    completed = 0
    with torch.no_grad():
        for images in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                features = model(images)
            global_blocks = []
            for feature in features[1:]:
                values = feature.float()
                global_blocks.extend(
                    (values.mean(dim=(-2, -1)), values.std(dim=(-2, -1), unbiased=False))
                )
            global_rows.append(torch.cat(global_blocks, dim=1).cpu().numpy())
            local = torch.nn.functional.adaptive_avg_pool2d(
                features[1].float(), (14, 14)
            )
            local = local.permute(0, 2, 3, 1).reshape(len(images), 196, -1)
            local_rows.append(local.cpu().numpy().astype(np.float32))
            completed += len(images)
            if completed % 128 < len(images) or completed == len(dataset):
                print(f"  {label}: {completed}/{len(dataset)} visual embeddings", flush=True)
    return np.concatenate(global_rows), np.concatenate(local_rows)


def smooth_max(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    matrix = np.stack((first, second), axis=1)
    maximum = np.max(matrix, axis=1, keepdims=True)
    return np.log(np.mean(np.exp(np.clip(matrix - maximum, -40, 0)), axis=1)) + maximum[:, 0]


def robust_scalar(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


class OneClassModel:
    def __init__(self, protocol: dict[str, object], seed: int) -> None:
        config = protocol["one_class_model"]
        self.global_scaler = StandardScaler()
        self.global_pca = PCA(
            n_components=int(config["global_pca_dimension"]),
            whiten=True,
            svd_solver="randomized",
            random_state=seed,
        )
        self.global_neighbors = NearestNeighbors(
            n_neighbors=int(config["global_neighbors"]), algorithm="brute", metric="euclidean"
        )
        self.local_scaler = StandardScaler()
        self.local_pca = PCA(
            n_components=int(config["local_pca_dimension"]),
            whiten=True,
            svd_solver="randomized",
            random_state=seed + 1,
        )
        self.local_clusters = MiniBatchKMeans(
            n_clusters=int(config["local_prototypes"]),
            batch_size=4096,
            max_iter=200,
            n_init=3,
            random_state=seed + 2,
        )
        self.local_sample_count = int(config["local_fit_patch_sample"])

    def fit(self, global_features: np.ndarray, local_features: np.ndarray, seed: int) -> None:
        global_z = self.global_scaler.fit_transform(global_features)
        global_pca = self.global_pca.fit_transform(global_z)
        self.global_neighbors.fit(global_pca)
        patches = local_features.reshape(-1, local_features.shape[-1])
        rng = np.random.default_rng(seed)
        count = min(self.local_sample_count, len(patches))
        sample = patches[rng.choice(len(patches), count, replace=False)]
        local_z = self.local_scaler.fit_transform(sample)
        local_pca = self.local_pca.fit_transform(local_z)
        self.local_clusters.fit(local_pca)

    def score(
        self, global_features: np.ndarray, local_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        global_pca = self.global_pca.transform(
            self.global_scaler.transform(global_features)
        )
        global_distance = self.global_neighbors.kneighbors(
            global_pca, return_distance=True
        )[0].mean(axis=1)
        local_scores = np.empty(len(local_features), dtype=np.float64)
        for start in range(0, len(local_features), 32):
            stop = min(start + 32, len(local_features))
            shape = local_features[start:stop].shape
            patches = local_features[start:stop].reshape(-1, shape[-1])
            projected = self.local_pca.transform(self.local_scaler.transform(patches))
            distance = self.local_clusters.transform(projected).min(axis=1)
            distance = distance.reshape(stop - start, shape[1])
            local_scores[start:stop] = np.quantile(distance, 0.95, axis=1)
        return global_distance, local_scores

    def save(self, path: Path) -> None:
        np.savez(
            path,
            global_scaler_mean=self.global_scaler.mean_,
            global_scaler_scale=self.global_scaler.scale_,
            global_pca_mean=self.global_pca.mean_,
            global_pca_components=self.global_pca.components_,
            global_pca_variance=self.global_pca.explained_variance_,
            global_reference=self.global_neighbors._fit_X,
            local_scaler_mean=self.local_scaler.mean_,
            local_scaler_scale=self.local_scaler.scale_,
            local_pca_mean=self.local_pca.mean_,
            local_pca_components=self.local_pca.components_,
            local_pca_variance=self.local_pca.explained_variance_,
            local_centers=self.local_clusters.cluster_centers_,
        )


def attach_scores(
    metadata: pd.DataFrame,
    raw_global: np.ndarray,
    raw_local: np.ndarray,
) -> pd.DataFrame:
    frame = metadata.reset_index(drop=True).copy()
    frame["visual_global_distance"] = raw_global
    frame["visual_local_distance"] = raw_local
    return frame


def fit_calibration(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    output = {}
    for name, column in (
        ("global", "visual_global_distance"),
        ("local", "visual_local_distance"),
    ):
        center, scale = robust_scalar(frame[column].to_numpy(dtype=np.float64))
        output[name] = {"column": column, "center": center, "scale": scale}
    return output


def add_detection_scores(
    frame: pd.DataFrame, calibration: dict[str, dict[str, float]]
) -> None:
    for name, config in calibration.items():
        frame[f"S_visual_{name}"] = (
            frame[str(config["column"])].to_numpy(dtype=np.float64)
            - float(config["center"])
        ) / float(config["scale"])
    frame["S_visual_union"] = smooth_max(
        frame["S_visual_global"].to_numpy(), frame["S_visual_local"].to_numpy()
    )


def auc(frame: pd.DataFrame, score: str) -> float:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int)
    return float(roc_auc_score(label, frame[score]))


def binary_metrics(
    frame: pd.DataFrame, score: str, threshold: float
) -> dict[str, float]:
    label = frame["label"].astype(str).str.lower().eq("fake").astype(int).to_numpy()
    values = frame[score].to_numpy(dtype=np.float64)
    decision = values > threshold
    real, fake = label == 0, label == 1
    return {
        "auroc": float(roc_auc_score(label, values)),
        "average_precision": float(average_precision_score(label, values)),
        "real_fpr": float(np.mean(decision[real])),
        "fake_tpr": float(np.mean(decision[fake])),
        "balanced_accuracy": float(0.5 * (np.mean(~decision[real]) + np.mean(decision[fake]))),
    }


def generator_metrics(frame: pd.DataFrame, score: str) -> dict[str, object]:
    real = frame.loc[frame["label"].astype(str).str.lower().eq("real")]
    by_generator = {}
    for generator, fake in frame.loc[
        frame["label"].astype(str).str.lower().eq("fake")
    ].groupby("generator"):
        pair = pd.concat([real, fake], ignore_index=True)
        by_generator[str(generator)] = auc(pair, score)
    return {
        "by_generator": by_generator,
        "macro": float(np.mean(list(by_generator.values()))),
        "minimum": float(min(by_generator.values())),
    }


def main() -> None:
    args = parse_args()
    protocol = dmfa.read_protocol(args.protocol)
    dmfa.verify_parents(protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    seed = int(protocol["seed"])
    dmfa.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = timm.create_model(
        str(protocol["backbone"]["name"]),
        pretrained=True,
        features_only=True,
        out_indices=(1, 2, 3, 4),
    ).to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    transform = create_transform(
        **resolve_model_data_config(backbone), is_training=False
    )
    data = protocol["data"]
    real = dmfa.read_real_metadata(Path(str(data["real_metadata"])))
    reference = real.loc[real["role"].eq("reference_fit")].reset_index(drop=True)
    pool = real.loc[real["role"].eq("threshold_calibration")].reset_index(drop=True)
    branch_fit, calibration = stable_half(pool, seed)
    heldout = real.loc[real["role"].eq("heldout_gate")].reset_index(drop=True)
    real_meta = {
        "reference": reference,
        "branch_fit": branch_fit,
        "calibration": calibration,
        "heldout": heldout,
    }
    embeddings = {}
    for name, metadata in real_meta.items():
        embeddings[name] = extract_embeddings(
            metadata,
            backbone,
            transform,
            device,
            args.batch_size,
            args.workers,
            f"real {name}",
        )
    one_class = OneClassModel(protocol, seed)
    one_class.fit(*embeddings["reference"], seed)
    one_class.save(args.output / "one_class_model.npz")
    real_frames = {}
    for name, metadata in real_meta.items():
        global_score, local_score = one_class.score(*embeddings[name])
        real_frames[name] = attach_scores(metadata, global_score, local_score)
    branch_calibration = fit_calibration(real_frames["branch_fit"])
    for frame in real_frames.values():
        add_detection_scores(frame, branch_calibration)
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
        "protocol_sha256": dmfa.sha256(args.protocol),
        "code_sha256": dmfa.sha256(Path(__file__)),
        "device": str(device),
        "fake_images_read_before_gate": 0,
        "gate": {
            "passed": passed,
            "primary": primary,
            "threshold": threshold,
            "source_thresholds": source_thresholds,
            "heldout_fpr": fpr,
        },
        "branch_calibration": branch_calibration,
    }
    with (args.output / "real_only_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(real_metrics, handle, indent=2, ensure_ascii=False)
    for name, frame in real_frames.items():
        frame.to_csv(args.output / f"real_{name}_scores.csv", index=False)
    print(json.dumps(real_metrics["gate"], indent=2), flush=True)
    if not passed:
        (args.output / "report.md").write_text(
            "# Real-only visual OC\n\nReal-only FPR gate failed; no fake image was read.\n",
            encoding="utf-8",
        )
        return

    tests = {
        "genimage": dmfa.read_test_metadata(
            Path(str(data["genimage_evaluation_metadata"])), "genimage", "evaluation"
        ),
        "chameleon_a": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_a_metadata"])),
            "chameleon_a",
            "strict_zero_shot",
        ),
        "chameleon_b": dmfa.read_test_metadata(
            Path(str(data["chameleon_block_b_metadata"])),
            "chameleon_b",
            "strict_zero_shot",
        ),
    }
    test_frames = {}
    for name, metadata in tests.items():
        features = extract_embeddings(
            metadata,
            backbone,
            transform,
            device,
            args.batch_size,
            args.workers,
            name,
        )
        frame = attach_scores(metadata, *one_class.score(*features))
        add_detection_scores(frame, branch_calibration)
        frame.to_csv(args.output / f"{name}_scores.csv", index=False)
        test_frames[name] = frame
    combined = pd.concat(
        [test_frames["chameleon_a"], test_frames["chameleon_b"]], ignore_index=True
    )
    evaluation: dict[str, object] = {"scores": {}}
    for score in ("S_visual_union", "S_visual_global", "S_visual_local"):
        score_threshold, _ = dmfa.source_worst_threshold(
            real_frames["calibration"], score, float(protocol["score"]["real_quantile"])
        )
        gen = generator_metrics(test_frames["genimage"], score)
        evaluation["scores"][score] = {
            "threshold": score_threshold,
            "heldout_fpr": dmfa.real_fpr(
                real_frames["heldout"], score, score_threshold
            ),
            "genimage": {
                **binary_metrics(test_frames["genimage"], score, score_threshold),
                "by_generator_auroc": gen["by_generator"],
                "macro_auroc": gen["macro"],
                "minimum_generator_auroc": gen["minimum"],
            },
            "chameleon_a": binary_metrics(
                test_frames["chameleon_a"], score, score_threshold
            ),
            "chameleon_b": binary_metrics(
                test_frames["chameleon_b"], score, score_threshold
            ),
            "chameleon_combined": binary_metrics(
                combined, score, score_threshold
            ),
        }
    with (args.output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2, ensure_ascii=False)
    result = evaluation["scores"][primary]
    report = (
        "# Real-only visual one-class result\n\n"
        f"Real gate: **PASS**, heldout FPR {fpr['overall']:.4f}.\n\n"
        f"GenImage Macro-AUROC: **{result['genimage']['macro_auroc']:.4f}**.\n\n"
        f"Chameleon combined AUROC: **{result['chameleon_combined']['auroc']:.4f}**.\n"
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
