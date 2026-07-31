from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import analyze_cimc_soft_nuisance_e2 as e2
import run_realonly_cimc_d0_v1_1 as full


def _frame(
    matrix: np.ndarray,
    sources: list[str],
    *,
    role: str,
    variant: str,
    identities: list[str] | None = None,
) -> pd.DataFrame:
    module = __import__("cyclo_pilot.conditional_innovation_cone", fromlist=["dummy"])
    if identities is None:
        identities = [f"{index:064x}" for index in range(len(sources))]
    result = pd.DataFrame(
        {
            "source": sources,
            "role": role,
            "variant": variant,
            "content_sha256": identities,
        }
    )
    for index, name in enumerate(module.FEATURE_NAMES):
        result[name] = np.asarray(matrix, dtype=np.float64)[:, index]
    return result


def _synthetic_frames(seed: int = 13) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sources = list(full.SOURCES)
    effect = np.linspace(-0.3, 0.7, 19)
    effect /= np.linalg.norm(effect)

    def balanced(count: int) -> tuple[np.ndarray, list[str], list[str]]:
        labels = [source for source in sources for _ in range(count)]
        identities = [f"{index + 1:064x}" for index in range(len(labels))]
        matrix = rng.normal(size=(len(labels), 19))
        for source_index, source in enumerate(sources):
            selected = np.asarray(labels) == source
            matrix[selected, source_index] += 0.25 * source_index
        return matrix, labels, identities

    scale, scale_sources, scale_ids = balanced(18)
    direction, direction_sources, direction_ids = balanced(10)
    intervention, intervention_sources, intervention_ids = balanced(10)
    predictor, predictor_sources, predictor_ids = balanced(12)
    reference, reference_sources, reference_ids = balanced(10)
    frames = {
        "scale_original": _frame(
            scale, scale_sources, role="scale_fit", variant="original", identities=scale_ids
        ),
        "direction_original": _frame(
            direction,
            direction_sources,
            role="direction_fit",
            variant="original",
            identities=direction_ids,
        ),
        "direction_rotation_fit": _frame(
            direction + 0.75 * effect,
            direction_sources,
            role="direction_fit",
            variant="rotation_fit",
            identities=direction_ids,
        ),
        "intervention_original": _frame(
            intervention,
            intervention_sources,
            role="intervention_gate",
            variant="original",
            identities=intervention_ids,
        ),
        "intervention_rotation_gate": _frame(
            intervention + 0.35 * effect,
            intervention_sources,
            role="intervention_gate",
            variant="rotation_gate",
            identities=intervention_ids,
        ),
        "predictor_original": _frame(
            predictor,
            predictor_sources,
            role="predictor_gate",
            variant="original",
            identities=predictor_ids,
        ),
        "reference_original": _frame(
            reference,
            reference_sources,
            role="reference_fit",
            variant="original",
            identities=reference_ids,
        ),
    }
    return frames


def test_frozen_covariance_candidates_and_unit_weights() -> None:
    rng = np.random.default_rng(7)
    values = rng.normal(size=(320, 19))
    labels = [source for source in full.SOURCES for _ in range(64)]
    geometry = e2.fit_robust_total_geometry(values, labels)
    direction = rng.normal(size=19)
    fits = {
        name: e2.fit_candidate(name, geometry.total_covariance, direction)
        for name in e2.CANDIDATE_ORDER
    }
    assert fits["full_total"].covariance_freedom == 190
    assert fits["semantic_block"].covariance_freedom == 63
    assert fits["diagonal_total"].covariance_freedom == 19
    assert np.allclose(
        fits["diagonal_total"].covariance,
        np.diag(np.diag(geometry.total_covariance)),
    )
    block = fits["semantic_block"].covariance
    assert np.allclose(block[:9, 9:], 0.0)
    for fit in fits.values():
        assert np.allclose(fit.covariance, fit.covariance.T)
        assert float(np.min(fit.floored_eigenvalues)) >= 1e-8
        assert np.isclose(np.linalg.norm(fit.weight), 1.0)


def test_candidate_selection_uses_frozen_lexicographic_rule() -> None:
    metrics = {
        name: {"minimum_source_auroc": 0.7, "pooled_auroc": 0.8}
        for name in e2.CANDIDATE_ORDER
    }
    assert e2.select_candidate(metrics) == "diagonal_total"
    metrics["semantic_block"] = {
        "minimum_source_auroc": 0.71,
        "pooled_auroc": 0.75,
    }
    assert e2.select_candidate(metrics) == "semantic_block"
    metrics["full_total"] = {
        "minimum_source_auroc": 0.71,
        "pooled_auroc": 0.76,
    }
    assert e2.select_candidate(metrics) == "full_total"


def test_soft_operator_uses_raw_19d_and_all_three_candidates() -> None:
    frames = _synthetic_frames()
    operator = e2.fit_soft_operator(frames, full.SOURCES)
    assert set(operator.candidates) == set(e2.CANDIDATE_ORDER)
    assert operator.selected_name in e2.CANDIDATE_ORDER
    assert operator.direction.shape == (19,)
    assert set(operator.source_unit_directions) == set(full.SOURCES)
    assert all(np.isfinite(item.weight).all() for item in operator.candidates.values())


def test_complete_loso_refits_four_sources_and_reselects_candidate() -> None:
    frames = _synthetic_frames(seed=17)
    views = {
        f"loso_holdout__{source}": frames for source in full.SOURCES
    }
    calibrators = {
        f"loso_holdout__{heldout}": SimpleNamespace(
            source_order=tuple(sorted(source for source in full.SOURCES if source != heldout)),
            center=np.zeros(9),
            scale=np.ones(9),
        )
        for heldout in full.SOURCES
    }
    result = e2.evaluate_complete_loso(views, calibrators)
    assert result["candidate_type_reselected_inside_every_fold"] is True
    assert set(result["folds"]) == set(full.SOURCES)
    for heldout, fold in result["folds"].items():
        assert heldout not in fold["operator"]["fit_sources"]
        assert len(fold["operator"]["fit_sources"]) == 4
        assert fold["operator"]["selected_candidate"] in e2.CANDIDATE_ORDER
        assert fold["heldout_intervention_migration_audit_nonblocking"][
            "pooled_auroc"
        ] >= 0.0


def test_no_source_predictor_or_forward_surface_is_present() -> None:
    source = Path(e2.__file__).read_text(encoding="utf-8")
    forbidden_calls = (
        "full.load_predictor(",
        "full.decode_path(",
        "full.decode_luma(",
        "full.infer_raw_batch(",
        "full.ensure_variant_artifacts(",
        "full.ledger_sha256_file(",
    )
    assert all(call not in source for call in forbidden_calls)
    assert "cache_replay.rebuild_cache_indices(" in source
    assert "full.load_raw_artifact(" in source
