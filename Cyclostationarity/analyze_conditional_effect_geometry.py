from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


DEFAULT_GENIMAGE = Path(
    r"D:\OOD\Cyclostationarity\outputs\cise_p3_dev"
    r"\genimage_development_features.csv"
)
DEFAULT_CHAMELEON_A = Path(
    r"D:\OOD\Cyclostationarity\outputs\cise_p3_confirmation\scores.csv"
)
DEFAULT_CHAMELEON_B = Path(
    r"D:\OOD\Cyclostationarity\outputs\cise_p5_confirmation\scores.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit historical conditional-residual effect geometry."
    )
    parser.add_argument("--genimage", type=Path, default=DEFAULT_GENIMAGE)
    parser.add_argument("--chameleon-a", type=Path, default=DEFAULT_CHAMELEON_A)
    parser.add_argument("--chameleon-b", type=Path, default=DEFAULT_CHAMELEON_B)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/conditional_effect_geometry"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def robust_transform(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center), axis=0)
    return center, np.maximum(scale, 1e-6)


def unit_effect(
    frame: pd.DataFrame,
    columns: list[str],
    center: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    real = (frame.loc[frame["label"].eq("real"), columns] - center) / scale
    fake = (frame.loc[frame["label"].eq("fake"), columns] - center) / scale
    effect = np.median(fake.to_numpy(), axis=0) - np.median(
        real.to_numpy(), axis=0
    )
    norm = float(np.linalg.norm(effect))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Degenerate fake-minus-real effect")
    return effect / norm


def paired_environment_frames(
    genimage: pd.DataFrame,
    chameleon_a: pd.DataFrame,
    chameleon_b: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    output: dict[str, pd.DataFrame] = {}
    real = genimage.loc[genimage["label"].eq("real")]
    for generator in sorted(
        genimage.loc[genimage["label"].eq("fake"), "generator"].unique()
    ):
        fake = genimage.loc[
            genimage["label"].eq("fake")
            & genimage["generator"].eq(generator)
        ]
        output[f"genimage:{generator}"] = pd.concat(
            (real, fake), ignore_index=True
        )
    output["chameleon:A"] = chameleon_a
    output["chameleon:B"] = chameleon_b
    return output


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    genimage = pd.read_csv(args.genimage)
    chameleon_a = pd.read_csv(args.chameleon_a)
    chameleon_b = pd.read_csv(args.chameleon_b)
    columns = [
        name
        for name in genimage.columns
        if name.startswith("conditional_")
        and name in chameleon_a.columns
        and name in chameleon_b.columns
    ]
    if len(columns) != 45:
        raise RuntimeError(f"Expected 45 shared features, found {len(columns)}")

    anchor_real = genimage.loc[genimage["label"].eq("real"), columns]
    center, scale = robust_transform(anchor_real.to_numpy(dtype=np.float64))
    environments = paired_environment_frames(genimage, chameleon_a, chameleon_b)
    names = list(environments)
    effects = np.stack(
        [
            unit_effect(frame, columns, center, scale)
            for frame in environments.values()
        ]
    )
    cosine = effects @ effects.T
    left, singular, right = np.linalg.svd(effects, full_matrices=False)
    energy = singular**2 / np.sum(singular**2)

    gen_mask = np.asarray([name.startswith("genimage:") for name in names])
    gen_direction = np.mean(effects[gen_mask], axis=0)
    gen_direction /= np.linalg.norm(gen_direction)
    ch_direction = np.mean(effects[~gen_mask], axis=0)
    ch_direction /= np.linalg.norm(ch_direction)

    coordinate_rows: list[dict[str, object]] = []
    for index, column in enumerate(columns):
        sign = 1.0 if gen_direction[index] >= 0.0 else -1.0
        aucs = {
            name: float(
                roc_auc_score(
                    frame["label"].eq("fake"),
                    sign * frame[column].to_numpy(dtype=np.float64),
                )
            )
            for name, frame in environments.items()
        }
        coordinate_rows.append(
            {
                "feature": column,
                "orientation_from_genimage_mean": int(sign),
                "minimum_environment_auc": float(min(aucs.values())),
                "mean_environment_auc": float(np.mean(list(aucs.values()))),
                **{f"auc_{name}": value for name, value in aucs.items()},
            }
        )
    coordinate_frame = pd.DataFrame(coordinate_rows).sort_values(
        ["minimum_environment_auc", "mean_environment_auc"],
        ascending=False,
    )
    coordinate_frame.to_csv(args.output / "coordinate_stability.csv", index=False)
    pd.DataFrame(cosine, index=names, columns=names).to_csv(
        args.output / "effect_cosines.csv"
    )
    mode_coordinates = left * singular[None, :]
    pd.DataFrame(
        mode_coordinates,
        index=names,
        columns=[f"mode_{index + 1}" for index in range(len(singular))],
    ).to_csv(args.output / "environment_mode_coordinates.csv")
    loading_rows = []
    for mode in range(min(3, len(singular))):
        for feature, loading in zip(columns, right[mode]):
            loading_rows.append(
                {"mode": mode + 1, "feature": feature, "loading": loading}
            )
    pd.DataFrame(loading_rows).to_csv(
        args.output / "mode_loadings.csv", index=False
    )

    metrics = {
        "status": "posthoc_historical_design_audit",
        "feature_count": len(columns),
        "environment_names": names,
        "input_sha256": {
            "genimage": sha256(args.genimage),
            "chameleon_a": sha256(args.chameleon_a),
            "chameleon_b": sha256(args.chameleon_b),
        },
        "singular_values": singular.tolist(),
        "mode_energy_fraction": energy.tolist(),
        "rank1_energy_fraction": float(energy[0]),
        "rank2_cumulative_energy_fraction": float(np.sum(energy[:2])),
        "genimage_mean_vs_chameleon_mean_cosine": float(
            gen_direction @ ch_direction
        ),
        "minimum_pairwise_cosine": float(
            np.min(cosine[np.triu_indices_from(cosine, k=1)])
        ),
        "top_stable_coordinates": coordinate_frame.head(10).to_dict(
            orient="records"
        ),
        "interpretation_boundary": (
            "This audit reuses historical labeled Chameleon results. It may "
            "motivate a new real-only mechanism family, but must not select "
            "or calibrate a detector later claimed as independent on these blocks."
        ),
    }
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    top = coordinate_frame.iloc[0]
    report = "\n".join(
        (
            "# Historical conditional-effect geometry audit",
            "",
            "This is a post-hoc design audit, not a new detector evaluation.",
            "",
            f"- Shared conditional features: {len(columns)}",
            f"- Rank-1 effect energy: {energy[0]:.4f}",
            f"- Rank-2 cumulative effect energy: {np.sum(energy[:2]):.4f}",
            "- GenImage-mean versus Chameleon-mean direction cosine: "
            f"{gen_direction @ ch_direction:.4f}",
            "- Best single stable coordinate: "
            f"`{top['feature']}` (minimum environment AUROC "
            f"{top['minimum_environment_auc']:.4f})",
            "",
            "## Design implication",
            "",
            "A single shared direction captures most, but not all, conditional "
            "residual shift. Two directions capture substantially more of the "
            "historical environment geometry, supporting a pre-registered "
            "real-intervention mechanism cone rather than another unconstrained "
            "one-class distance or a single fake-fitted vector.",
            "",
            "These same Chameleon blocks cannot serve as a fresh confirmation "
            "for a method motivated by this audit.",
            "",
        )
    )
    (args.output / "report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
