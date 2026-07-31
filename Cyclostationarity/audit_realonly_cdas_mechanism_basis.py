"""Post-mortem real-only mechanism-basis audit for CDAS D0.

This script is intentionally restricted to artifacts already produced by the
failed real-only D0 run.  It never opens a fake or Chameleon file and it cannot
create an unlock checkpoint.  All score normalizers and thresholds use the
fixed direction-fit and threshold-calibration roles; heldout is evaluation
only.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs" / "realonly_cdas"
AUDIT_PATH = OUTPUT / "mechanism_basis_audit.json"
REPORT_PATH = OUTPUT / "report.md"
BEGIN_MARKER = "<!-- CDAS_MECHANISM_BASIS_AUDIT_BEGIN -->"
END_MARKER = "<!-- CDAS_MECHANISM_BASIS_AUDIT_END -->"
SOURCE_ORDER = ("coco_train", "imagenet", "lsun")

REAL_ONLY_INPUTS = {
    "projection": "projection.npz",
    "real_metrics": "real_only_metrics.json",
    "reference": "real_reference_scores.csv",
    "threshold": "real_threshold_scores.csv",
    "heldout": "real_heldout_scores.csv",
    "shaped_primary": "real_surrogate_shaped_lambda_1p0_features.csv",
    "flat_primary": "real_surrogate_flat_lambda_1p0_features.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_path(value: str) -> str:
    return str(value).replace("\\", "/").casefold()


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    value = float(np.clip(cosine(left, right), -1.0, 1.0))
    return float(np.degrees(np.arccos(value)))


def spectral_rank(matrix: np.ndarray) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    singular = np.linalg.svd(values, full_matrices=False, compute_uv=False)
    tolerance = (
        max(values.shape) * np.finfo(np.float64).eps * singular[0]
        if len(singular) and singular[0] > 0.0
        else 0.0
    )
    numerical_rank = int(np.sum(singular > tolerance))
    energy = singular**2
    if float(np.sum(energy)) > 0.0:
        probability = energy / np.sum(energy)
        positive = probability > 0.0
        entropy_rank = float(
            np.exp(-np.sum(probability[positive] * np.log(probability[positive])))
        )
        stable_rank = float(np.sum(energy) / energy[0])
        cumulative = np.cumsum(probability)
    else:
        probability = np.zeros_like(energy)
        entropy_rank = 0.0
        stable_rank = 0.0
        cumulative = np.zeros_like(energy)
    return {
        "shape": list(values.shape),
        "singular_values": singular.tolist(),
        "numerical_rank": numerical_rank,
        "entropy_effective_rank": entropy_rank,
        "stable_rank": stable_rank,
        "squared_singular_value_fractions": probability.tolist(),
        "cumulative_energy_fraction": cumulative.tolist(),
    }


def align_to_original(
    original: pd.DataFrame, variant: pd.DataFrame
) -> pd.DataFrame:
    lookup = variant.copy()
    lookup["_key"] = lookup["path"].astype(str).map(canonical_path)
    if lookup["_key"].duplicated().any():
        raise RuntimeError("Duplicate variant path")
    lookup = lookup.set_index("_key")
    keys = original["path"].astype(str).map(canonical_path)
    if not keys.isin(lookup.index).all():
        raise RuntimeError("Variant misses a direction-fit original")
    return lookup.loc[keys].reset_index(drop=True)


def source_effects(
    original: pd.DataFrame,
    first: pd.DataFrame,
    second: pd.DataFrame,
    features: list[str],
    scale: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    effects: dict[str, np.ndarray] = {}
    for source in SOURCE_ORDER:
        mask = original["source"].astype(str).eq(source).to_numpy()
        if int(np.sum(mask)) == 0:
            raise RuntimeError(f"Missing source {source}")
        paired = (
            first.loc[mask, features].to_numpy(np.float64)
            - second.loc[mask, features].to_numpy(np.float64)
        ) / scale[None, :]
        effects[source] = np.median(paired, axis=0)
    consensus = np.median(np.stack(list(effects.values())), axis=0)
    return effects, consensus


def direction_consistency(
    source_vectors: dict[str, np.ndarray], consensus: np.ndarray
) -> dict[str, Any]:
    pairwise = {}
    sources = list(SOURCE_ORDER)
    for first in range(len(sources)):
        for second in range(first + 1, len(sources)):
            key = f"{sources[first]}__{sources[second]}"
            pairwise[key] = cosine(
                source_vectors[sources[first]], source_vectors[sources[second]]
            )
    consensus_cosines = {
        source: cosine(vector, consensus)
        for source, vector in source_vectors.items()
    }
    nonzero = np.abs(consensus) > 1e-12
    sign_agreement = {
        source: float(
            np.mean(np.sign(vector[nonzero]) == np.sign(consensus[nonzero]))
        )
        if np.any(nonzero)
        else 0.0
        for source, vector in source_vectors.items()
    }
    return {
        "source_vector_norms": {
            source: float(np.linalg.norm(vector))
            for source, vector in source_vectors.items()
        },
        "pairwise_cosines": pairwise,
        "minimum_pairwise_cosine": float(min(pairwise.values())),
        "cosine_to_source_balanced_median": consensus_cosines,
        "minimum_cosine_to_source_balanced_median": float(
            min(consensus_cosines.values())
        ),
        "coordinate_sign_agreement_to_consensus": sign_agreement,
        "source_matrix_rank": spectral_rank(
            np.stack([source_vectors[source] for source in SOURCE_ORDER])
        ),
    }


def nuisance_basis(
    reference: pd.DataFrame,
    features: list[str],
    center: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    z = (
        reference[features].to_numpy(np.float64) - center[None, :]
    ) / scale[None, :]
    source_centers = np.stack(
        [
            np.median(
                z[reference["source"].astype(str).eq(source).to_numpy()],
                axis=0,
            )
            for source in SOURCE_ORDER
        ]
    )
    balanced_center = np.mean(source_centers, axis=0)
    contrasts = source_centers - balanced_center[None, :]
    _, singular, right = np.linalg.svd(contrasts, full_matrices=False)
    tolerance = max(contrasts.shape) * np.finfo(np.float64).eps * singular[0]
    numerical_rank = int(np.sum(singular > tolerance))
    rank = min(2, numerical_rank)
    basis = right[:rank].T
    audit = {
        "construction": (
            "source-wise coordinate medians of direction-fit originals in the "
            "frozen 45D robust coordinates, centered by their equal-source mean"
        ),
        "source_order": list(SOURCE_ORDER),
        "source_centers": source_centers.tolist(),
        "source_contrast_matrix_rank": spectral_rank(contrasts),
        "basis_rank": int(rank),
        "basis_orthonormality_max_abs_error": float(
            np.max(np.abs(basis.T @ basis - np.eye(rank))) if rank else 0.0
        ),
        "source_contrast_reconstruction_relative_error": float(
            np.linalg.norm(contrasts - contrasts @ basis @ basis.T)
            / max(np.linalg.norm(contrasts), np.finfo(np.float64).tiny)
        )
        if rank
        else 1.0,
    }
    return basis, audit


def project_orthogonal(vector: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[1] == 0:
        return vector.copy()
    return vector - basis @ (basis.T @ vector)


def retention_audit(
    vectors: dict[str, np.ndarray], basis: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    projected = {
        name: project_orthogonal(vector, basis)
        for name, vector in vectors.items()
    }
    audit = {}
    for name in vectors:
        original_norm = float(np.linalg.norm(vectors[name]))
        projected_norm = float(np.linalg.norm(projected[name]))
        audit[name] = {
            "original_norm": original_norm,
            "orthogonal_norm": projected_norm,
            "retained_norm_fraction": float(
                projected_norm / original_norm if original_norm else 0.0
            ),
            "removed_energy_fraction": float(
                1.0 - (projected_norm / original_norm) ** 2
                if original_norm
                else 1.0
            ),
            "maximum_nuisance_inner_product_after_projection": float(
                np.max(np.abs(basis.T @ projected[name]))
                if basis.shape[1]
                else 0.0
            ),
        }
    return projected, audit


def robust_scalar_fit(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(
        max(1.4826 * np.median(np.abs(values - center)), 1e-6)
    )
    return center, scale


def wilson(successes: int, count: int) -> list[float]:
    z = 1.959963984540054
    p = successes / count
    denominator = 1.0 + z * z / count
    center = (p + z * z / (2.0 * count)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / count + z * z / (4.0 * count * count))
        / denominator
    )
    return [float(center - half), float(center + half)]


def fpr_audit(frame: pd.DataFrame, score: str, threshold: float) -> dict[str, Any]:
    def one(values: np.ndarray) -> dict[str, Any]:
        decisions = values > threshold
        false_positive_count = int(np.sum(decisions))
        count = int(len(decisions))
        return {
            "fpr": float(false_positive_count / count),
            "false_positive_count": false_positive_count,
            "count": count,
            "wilson_95_ci": wilson(false_positive_count, count),
        }

    return {
        "overall": one(frame[score].to_numpy(np.float64)),
        "by_source": {
            str(source): one(group[score].to_numpy(np.float64))
            for source, group in frame.groupby("source", sort=True)
        },
    }


def fit_and_apply_scores(
    reference: pd.DataFrame,
    threshold_frame: pd.DataFrame,
    heldout: pd.DataFrame,
    features: list[str],
    center: np.ndarray,
    scale: np.ndarray,
    directions: dict[str, np.ndarray],
) -> dict[str, Any]:
    frames = {
        "reference": reference.copy(),
        "threshold": threshold_frame.copy(),
        "heldout": heldout.copy(),
    }
    z = {
        name: np.clip(
            (frame[features].to_numpy(np.float64) - center[None, :])
            / scale[None, :],
            -8.0,
            8.0,
        )
        for name, frame in frames.items()
    }
    normalizers: dict[str, dict[str, float]] = {}
    for name, direction in directions.items():
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            raise RuntimeError(f"Zero {name} direction")
        unit = direction / norm
        reference_raw = z["reference"] @ unit
        score_center, score_scale = robust_scalar_fit(reference_raw)
        normalizers[name] = {
            "direction_norm": norm,
            "reference_center": score_center,
            "reference_scale": score_scale,
        }
        for frame_name, frame in frames.items():
            frame[f"S_{name}"] = (
                z[frame_name] @ unit - score_center
            ) / score_scale
    for frame in frames.values():
        frame["S_cone"] = np.maximum(
            frame["S_loss"].to_numpy(np.float64),
            frame["S_shape"].to_numpy(np.float64),
        )

    output: dict[str, Any] = {
        "score_definition": (
            "frozen robust coordinates are clipped to [-8,8], each ray is "
            "unit-normalized and median/MAD-standardized on fixed direction_fit "
            "originals; S_cone=max(S_loss,S_shape)"
        ),
        "normalizers": normalizers,
        "scores": {},
    }
    for score in ("S_loss", "S_shape", "S_cone"):
        source_thresholds = {
            str(source): float(
                np.quantile(group[score].to_numpy(np.float64), 0.95, method="higher")
            )
            for source, group in frames["threshold"].groupby("source", sort=True)
        }
        fixed_threshold = float(max(source_thresholds.values()))
        loso = {}
        for excluded in SOURCE_ORDER:
            contributing = {
                source: value
                for source, value in source_thresholds.items()
                if source != excluded
            }
            loso_threshold = float(max(contributing.values()))
            excluded_heldout = frames["heldout"].loc[
                frames["heldout"]["source"].astype(str).eq(excluded)
            ]
            loso[excluded] = {
                "threshold_from_other_sources": loso_threshold,
                "contributing_source_thresholds": contributing,
                "excluded_source_heldout": fpr_audit(
                    excluded_heldout, score, loso_threshold
                )["overall"],
            }
        output["scores"][score] = {
            "fixed_threshold": fixed_threshold,
            "source_thresholds": source_thresholds,
            "reference_fpr": fpr_audit(
                frames["reference"], score, fixed_threshold
            ),
            "heldout_fpr": fpr_audit(
                frames["heldout"], score, fixed_threshold
            ),
            "leave_one_source_out_threshold_audit": loso,
        }
    return output


def append_report(audit: dict[str, Any]) -> None:
    before = audit["directions"]["before_nuisance_projection"]
    after = audit["directions"]["after_nuisance_projection"]
    retention = audit["nuisance_projection"]["consensus_direction_retention"]
    pre_fpr = audit["fixed_real_score_audit"]["before_projection"]["scores"][
        "S_cone"
    ]["heldout_fpr"]
    post_fpr = audit["fixed_real_score_audit"]["after_projection"]["scores"][
        "S_cone"
    ]["heldout_fpr"]
    pre_score = audit["fixed_real_score_audit"]["before_projection"]["scores"][
        "S_cone"
    ]
    post_score = audit["fixed_real_score_audit"]["after_projection"]["scores"][
        "S_cone"
    ]
    pre_by_source = ", ".join(
        f"{source}={detail['fpr']:.4f}"
        for source, detail in pre_fpr["by_source"].items()
    )
    post_by_source = ", ".join(
        f"{source}={detail['fpr']:.4f}"
        for source, detail in post_fpr["by_source"].items()
    )
    pre_loso = {
        source: values["excluded_source_heldout"]["fpr"]
        for source, values in pre_score[
            "leave_one_source_out_threshold_audit"
        ].items()
    }
    post_loso = {
        source: values["excluded_source_heldout"]["fpr"]
        for source, values in post_score[
            "leave_one_source_out_threshold_audit"
        ].items()
    }
    section = "\n".join(
        [
            BEGIN_MARKER,
            "",
            "## Real-only mechanism-basis post-mortem",
            "",
            "This audit uses only the already generated real-only CDAS CSVs. "
            "It does not unlock D0 and reads no fake or Chameleon artifact.",
            "",
            f"- Loss/shape direction cosine before nuisance removal: "
            f"**{before['loss_shape_cosine']:.4f}** "
            f"({before['loss_shape_angle_degrees']:.2f} degrees).",
            f"- Joint two-ray entropy effective rank: "
            f"**{before['joint_rank']['entropy_effective_rank']:.4f}** before, "
            f"**{after['joint_rank']['entropy_effective_rank']:.4f}** after.",
            f"- Source-nuisance rank: "
            f"**{audit['source_nuisance_subspace']['basis_rank']}**.",
            f"- Retained norm: loss "
            f"**{retention['loss']['retained_norm_fraction']:.4f}**, shape "
            f"**{retention['shape']['retained_norm_fraction']:.4f}**.",
            f"- Minimum cross-source cosine after removal: loss "
            f"**{after['loss_cross_source']['minimum_pairwise_cosine']:.4f}**, "
            f"shape **{after['shape_cross_source']['minimum_pairwise_cosine']:.4f}**.",
            f"- Fixed-real cone heldout FPR: "
            f"**{pre_fpr['overall']['fpr']:.4f}** before, "
            f"**{post_fpr['overall']['fpr']:.4f}** after.",
            f"- Cone heldout FPR by source before: {pre_by_source}.",
            f"- Cone heldout FPR by source after: {post_by_source}.",
            f"- Worst leave-one-source-out cone FPR: "
            f"**{max(pre_loso.values()):.4f}** before, "
            f"**{max(post_loso.values()):.4f}** after; the excluded source is "
            f"**{max(post_loso, key=post_loso.get)}** after projection.",
            "",
            audit["interpretation"],
            "",
            END_MARKER,
        ]
    )
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if BEGIN_MARKER in existing and END_MARKER in existing:
        prefix = existing.split(BEGIN_MARKER, 1)[0].rstrip()
        suffix = existing.split(END_MARKER, 1)[1].lstrip()
        updated = prefix + "\n\n" + section
        if suffix:
            updated += "\n\n" + suffix
    else:
        updated = existing.rstrip() + "\n\n" + section
    REPORT_PATH.write_text(updated.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    paths = {name: OUTPUT / value for name, value in REAL_ONLY_INPUTS.items()}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    metrics = json.loads(paths["real_metrics"].read_text(encoding="utf-8"))
    if metrics.get("fake_images_read") != 0 or metrics.get("chameleon_images_read") != 0:
        raise RuntimeError("The source real-only run is not clean")
    if metrics.get("all_real_gates_passed") is not False:
        raise RuntimeError("This post-mortem is frozen for the failed CDAS D0 run")

    with np.load(paths["projection"], allow_pickle=False) as archive:
        features = archive["feature_names"].astype(str).tolist()
        center = archive["center"].astype(np.float64)
        scale = archive["scale"].astype(np.float64)
    reference = pd.read_csv(paths["reference"])
    threshold_frame = pd.read_csv(paths["threshold"])
    heldout = pd.read_csv(paths["heldout"])
    shaped_all = pd.read_csv(paths["shaped_primary"])
    flat_all = pd.read_csv(paths["flat_primary"])
    shaped = align_to_original(reference, shaped_all)
    flat = align_to_original(reference, flat_all)

    loss_sources, d_loss = source_effects(
        reference, shaped, reference, features, scale
    )
    shape_sources, d_shape = source_effects(
        reference, shaped, flat, features, scale
    )
    before = {
        "definition": (
            "d_loss is the componentwise median across three source-wise "
            "medians of (shaped-original)/frozen_MAD; d_shape analogously uses "
            "(shaped-matched_flat)/frozen_MAD"
        ),
        "d_loss": d_loss.tolist(),
        "d_shape": d_shape.tolist(),
        "loss_shape_cosine": cosine(d_loss, d_shape),
        "loss_shape_angle_degrees": angle_degrees(d_loss, d_shape),
        "joint_rank": spectral_rank(np.stack((d_loss, d_shape))),
        "loss_cross_source": direction_consistency(loss_sources, d_loss),
        "shape_cross_source": direction_consistency(shape_sources, d_shape),
    }

    basis, nuisance_audit = nuisance_basis(
        reference, features, center, scale
    )
    projected_consensus, consensus_retention = retention_audit(
        {"loss": d_loss, "shape": d_shape}, basis
    )
    projected_loss_sources, loss_source_retention = retention_audit(
        loss_sources, basis
    )
    projected_shape_sources, shape_source_retention = retention_audit(
        shape_sources, basis
    )
    d_loss_orth = projected_consensus["loss"]
    d_shape_orth = projected_consensus["shape"]
    after = {
        "d_loss_orthogonal": d_loss_orth.tolist(),
        "d_shape_orthogonal": d_shape_orth.tolist(),
        "loss_shape_cosine": cosine(d_loss_orth, d_shape_orth),
        "loss_shape_angle_degrees": angle_degrees(
            d_loss_orth, d_shape_orth
        ),
        "joint_rank": spectral_rank(
            np.stack((d_loss_orth, d_shape_orth))
        ),
        "loss_cross_source": direction_consistency(
            projected_loss_sources, d_loss_orth
        ),
        "shape_cross_source": direction_consistency(
            projected_shape_sources, d_shape_orth
        ),
    }
    score_before = fit_and_apply_scores(
        reference,
        threshold_frame,
        heldout,
        features,
        center,
        scale,
        {"loss": d_loss, "shape": d_shape},
    )
    score_after = fit_and_apply_scores(
        reference,
        threshold_frame,
        heldout,
        features,
        center,
        scale,
        {"loss": d_loss_orth, "shape": d_shape_orth},
    )

    min_retention = min(
        consensus_retention["loss"]["retained_norm_fraction"],
        consensus_retention["shape"]["retained_norm_fraction"],
    )
    min_cross_source_after = min(
        after["loss_cross_source"]["minimum_pairwise_cosine"],
        after["shape_cross_source"]["minimum_pairwise_cosine"],
    )
    interpretation = (
        "This is descriptive real-only evidence about whether the two mechanism "
        "rays survive removal of the fixed source-center subspace. No cutoff for "
        "retained norm, cross-source cosine, effective rank, or FPR was registered, "
        "so the audit reports those quantities without turning them into a new "
        "gate. It does not repair the frozen D0 failure and does not authorize "
        "downstream access."
    )
    audit = {
        "name": "CDAS D0 real-only nuisance-orthogonal mechanism-basis audit",
        "status": "exploratory_post_mortem_not_an_unlock",
        "input_sha256": {
            name: sha256(path) for name, path in paths.items()
        },
        "fake_files_read": 0,
        "chameleon_files_read": 0,
        "heldout_used_for_fit_or_selection": False,
        "directions": {
            "before_nuisance_projection": before,
            "after_nuisance_projection": after,
        },
        "source_nuisance_subspace": nuisance_audit,
        "nuisance_projection": {
            "consensus_direction_retention": consensus_retention,
            "loss_source_direction_retention": loss_source_retention,
            "shape_source_direction_retention": shape_source_retention,
        },
        "fixed_real_score_audit": {
            "roles": {
                "reference_fit": int(len(reference)),
                "threshold_calibration": int(len(threshold_frame)),
                "heldout_gate": int(len(heldout)),
            },
            "heldout_used_to_choose_direction_normalizer_or_threshold": False,
            "before_projection": score_before,
            "after_projection": score_after,
        },
        "decision_boundary": {
            "confirmatory_gate": False,
            "thresholds_searched": False,
            "subspace_rank_searched": False,
            "d0_unlock_authorized": False,
            "minimum_observed_retained_norm_fraction": min_retention,
            "minimum_observed_cross_source_cosine_after_projection": (
                min_cross_source_after
            ),
        },
        "interpretation": interpretation,
    }
    AUDIT_PATH.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    append_report(audit)
    summary = {
        "audit_path": str(AUDIT_PATH),
        "loss_shape_cosine_before": before["loss_shape_cosine"],
        "loss_shape_cosine_after": after["loss_shape_cosine"],
        "nuisance_rank": nuisance_audit["basis_rank"],
        "retained_norm_fraction": {
            name: values["retained_norm_fraction"]
            for name, values in consensus_retention.items()
        },
        "minimum_cross_source_cosine_after": min_cross_source_after,
        "cone_heldout_fpr_before": score_before["scores"]["S_cone"][
            "heldout_fpr"
        ]["overall"]["fpr"],
        "cone_heldout_fpr_after": score_after["scores"]["S_cone"][
            "heldout_fpr"
        ]["overall"]["fpr"],
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
