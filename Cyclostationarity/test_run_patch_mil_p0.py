from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

import run_patch_mil_p0 as runner
import build_patch_mil_p0_preflight as builder


def synthetic_structure() -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    groups: list[str] = []
    for group_id in runner.GROUP_IDS:
        labels.extend([0] * 20 + [1] * 20)
        groups.extend([group_id] * 40)
    return np.asarray(labels, dtype=np.int64), np.asarray(groups, dtype=object)


def synthetic_manifest() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for index, (group_id, generator) in enumerate(zip(runner.GROUP_IDS, runner.GENERATORS)):
        fold_id = f"fold{index}_holdout_{generator}"
        for local in range(40):
            fake = local >= 20
            path = (
                f"D:\\synthetic\\{group_id}\\ILSVRC2012_val_{index:02d}{local:03d}.JPEG"
                if not fake
                else f"D:\\synthetic\\{group_id}\\row_{local:02d}.png"
            )
            rows.append({
                "manifest_row_id": str(len(rows)),
                "fold_id": fold_id,
                "group_id": group_id,
                "path": path,
                "source": "genimage",
                "role": "development_test",
                "label": "fake" if fake else "real",
                "generator": generator if fake else "real",
                "paired_generator": generator,
                "content_id": f"content_{index}_{local}",
                "selection_sha256": runner.selection_hash(path),
                "S_P3": repr(float(index + local / 100.0)),
            })
    return rows


def test_all_equal_topk_has_uniform_spatial_gradient() -> None:
    logits = torch.zeros((2, 196), dtype=torch.float64, requires_grad=True)
    score = runner.boundary_tie_averaged_topk_mean(logits, 20)
    assert torch.equal(score, torch.zeros(2, dtype=torch.float64))
    score.sum().backward()
    expected = torch.full_like(logits, 1.0 / 196.0)
    torch.testing.assert_close(logits.grad, expected, rtol=0.0, atol=1e-15)
    torch.testing.assert_close(logits.grad.sum(dim=1), torch.ones(2, dtype=torch.float64))


def test_partial_cutoff_tie_shares_only_residual_mass() -> None:
    logits = torch.tensor([[5.0, 4.0, 3.0, 3.0, 3.0, 1.0]], requires_grad=True)
    score = runner.boundary_tie_averaged_topk_mean(logits, 4)
    assert float(score) == pytest.approx((5.0 + 4.0 + 3.0 + 3.0) / 4.0)
    score.backward()
    expected = torch.tensor([[0.25, 0.25, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.0]])
    torch.testing.assert_close(logits.grad, expected, rtol=0.0, atol=1e-7)


def test_topk_forward_is_bit_exact_under_large_partial_tie() -> None:
    logits = torch.tensor(
        [[1.0e20, 1.0e19, 3.0, 3.0, 3.0, -1.0e20]],
        dtype=torch.float32,
        requires_grad=True,
    )
    observed = runner.boundary_tie_averaged_topk_mean(logits, 4)
    exact = torch.topk(logits.detach(), 4, dim=1).values.mean(dim=1)
    assert torch.equal(observed.detach(), exact)


def test_topk_forward_and_gradient_are_spatial_permutation_equivariant() -> None:
    original = torch.tensor(
        [[2.0, 1.0, 1.0, 1.0, -1.0, 4.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    permutation = torch.tensor([3, 6, 0, 5, 2, 1, 4])
    permuted = original.detach()[:, permutation].clone().requires_grad_(True)
    first = runner.boundary_tie_averaged_topk_mean(original, 4)
    second = runner.boundary_tie_averaged_topk_mean(permuted, 4)
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
    first.backward()
    second.backward()
    torch.testing.assert_close(permuted.grad, original.grad[:, permutation], rtol=0.0, atol=0.0)


def test_non_tied_topk_matches_ordinary_value_and_gradient() -> None:
    logits = torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]], requires_grad=True)
    ordinary = logits.topk(3, dim=1).values.mean(dim=1)
    balanced = runner.boundary_tie_averaged_topk_mean(logits, 3)
    torch.testing.assert_close(balanced, ordinary, rtol=0.0, atol=0.0)
    balanced.backward()
    torch.testing.assert_close(
        logits.grad,
        torch.tensor([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0]]),
        rtol=0.0,
        atol=1e-7,
    )


def test_gap_control_is_exact_all_patch_mean() -> None:
    logits = torch.randn((3, 196), generator=torch.Generator().manual_seed(71))
    observed = runner.boundary_tie_averaged_topk_mean(logits, 196)
    torch.testing.assert_close(observed, logits.mean(dim=1), rtol=0.0, atol=1e-7)


def test_initial_hardmax_splits_gradient_and_bias_is_fixed() -> None:
    labels, groups = synthetic_structure()
    # Five groups are the fold-training population.
    labels = labels[:200]
    groups = groups[:200]
    generator = torch.Generator().manual_seed(17)
    features = torch.randn((200, 20, 4), generator=generator)
    fit = runner.fit_head(
        features, labels, groups, runner.GROUP_IDS[:5], top_k=20, steps=1
    )
    assert fit.initial_audit["spread"] == 0.0
    assert fit.initial_audit["bias_gradient_abs"] == 0.0
    assert fit.b == 0.0
    assert all(
        value == pytest.approx(0.2)
        for value in fit.initial_audit["hardmax_tie_gradients"].values()
    )


def test_heldout_feature_and_label_poison_cannot_change_fold_fit() -> None:
    labels, groups = synthetic_structure()
    generator = torch.Generator().manual_seed(23)
    features = torch.randn((240, 20, 5), generator=generator)
    _, baseline, _ = runner.fit_logo_fold(
        features, labels, groups, runner.GROUP_IDS[0], steps=3
    )
    poisoned_features = features.clone()
    heldout = groups == runner.GROUP_IDS[0]
    poisoned_features[torch.as_tensor(heldout)] = 1.0e12
    poisoned_labels = labels.copy()
    poisoned_labels[heldout] = 1 - poisoned_labels[heldout]
    _, poisoned, _ = runner.fit_logo_fold(
        poisoned_features, poisoned_labels, groups, runner.GROUP_IDS[0], steps=3
    )
    assert np.array_equal(baseline.w, poisoned.w)
    assert baseline.b == poisoned.b == 0.0
    assert baseline.initial_audit == poisoned.initial_audit
    assert baseline.final_group_losses == poisoned.final_group_losses


def test_gap_fold_heldout_poison_cannot_change_fit() -> None:
    labels, groups = synthetic_structure()
    features = torch.randn(
        (240, 196, 5), generator=torch.Generator().manual_seed(29)
    ).mean(dim=1, keepdim=True)
    _, baseline, _ = runner.fit_logo_fold(
        features, labels, groups, runner.GROUP_IDS[2], steps=3, top_k=1
    )
    poisoned = features.clone()
    heldout = groups == runner.GROUP_IDS[2]
    poisoned[torch.as_tensor(heldout)] = -1.0e12
    _, observed, _ = runner.fit_logo_fold(
        poisoned, labels, groups, runner.GROUP_IDS[2], steps=3, top_k=1
    )
    assert np.array_equal(baseline.w, observed.w)
    assert baseline.initial_audit == observed.initial_audit


@pytest.mark.parametrize("dimension", [7, 41, 1000])
def test_negative_control_fold_fit_is_physically_heldout_isolated(dimension: int) -> None:
    labels, groups = synthetic_structure()
    rng = np.random.default_rng(43 + dimension)
    features = rng.normal(size=(240, dimension))
    _, baseline = runner.fit_logistic_fold(
        features, labels, groups, runner.GROUP_IDS[0], 0
    )
    poisoned = features.copy()
    poisoned[groups == runner.GROUP_IDS[0]] = 1.0e9
    _, observed = runner.fit_logistic_fold(
        poisoned, labels, groups, runner.GROUP_IDS[0], 0
    )
    for key in ("mean", "std", "coef", "intercept", "n_iter"):
        assert np.array_equal(baseline[key], observed[key])


def test_toy_full_model_hook_captures_once_and_is_removed() -> None:
    class Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer3 = torch.nn.Identity()
            self.forward_count = 0

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            self.forward_count += 1
            hidden = self.layer3(value + 2.0)
            return hidden.sum(dim=1, keepdim=True)

    model = Toy()
    inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ledger = runner.AccessLedger(authorized=True)
    hidden, logits = runner.forward_with_layer3_capture(model, inputs, ledger)
    assert model.forward_count == 1
    torch.testing.assert_close(hidden, inputs + 2.0)
    torch.testing.assert_close(logits, (inputs + 2.0).sum(dim=1, keepdim=True))
    assert len(model.layer3._forward_hooks) == 0
    assert ledger.model_forward_calls == 1 and ledger.images_forwarded == 3


def test_chameleon_is_rejected_before_image_open_or_stat(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"image_open": 0, "stat": 0}

    def forbidden_image_open(*args: object, **kwargs: object) -> None:
        calls["image_open"] += 1
        raise AssertionError("Image.open must not be reached")

    def forbidden_stat(*args: object, **kwargs: object) -> None:
        calls["stat"] += 1
        raise AssertionError("Path.stat must not be reached")

    monkeypatch.setattr(runner.Image, "open", forbidden_image_open)
    monkeypatch.setattr(Path, "stat", forbidden_stat)
    ledger = runner.AccessLedger(authorized=True)
    with pytest.raises(runner.ProtocolViolation, match="Chameleon hard deny"):
        runner.preprocess_image("D:/ChAmElEoN/real/example.png", ledger)
    assert calls == {"image_open": 0, "stat": 0}
    assert ledger.image_paths_opened == []


def test_missing_execution_grant_stops_before_model_or_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        runner, "build_backbone",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("model constructed")),
    )
    with pytest.raises(runner.ExecutionNotAuthorized):
        runner.execute_protocol(None, tmp_path / "output", authorized=False)  # type: ignore[arg-type]
    assert not (tmp_path / "output").exists()


def test_default_run_directory_is_distinct_from_manifest_registry() -> None:
    assert runner.DEFAULT_OUTPUT == runner.ROOT / "outputs" / "patch_mil_p0" / "run_v0_1"
    assert runner.DEFAULT_OUTPUT.parent / "manifest.csv" != runner.DEFAULT_OUTPUT / "manifest.csv"


def test_existing_final_and_stale_staging_are_rejected_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run_v0_1"
    monkeypatch.setattr(runner, "DEFAULT_OUTPUT", output)
    output.mkdir()
    with pytest.raises(runner.ProtocolViolation, match="existing run directory"):
        runner.execute_protocol(None, output, authorized=True)  # type: ignore[arg-type]
    output.rmdir()
    stale = tmp_path / ".run_v0_1.staging.123"
    stale.mkdir()
    with pytest.raises(runner.ProtocolViolation, match="stale incomplete"):
        runner.execute_protocol(None, output, authorized=True)  # type: ignore[arg-type]


def test_interrupted_staging_never_publishes_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run_v0_1"
    monkeypatch.setattr(runner, "DEFAULT_OUTPUT", output)
    monkeypatch.setattr(
        runner,
        "configure_determinism",
        lambda: (_ for _ in ()).throw(RuntimeError("synthetic interruption")),
    )
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        runner.execute_protocol(None, output, authorized=True)  # type: ignore[arg-type]
    assert not output.exists()
    staged = list(tmp_path.glob(".run_v0_1.staging.*"))
    assert len(staged) == 1
    assert '"INCOMPLETE"' in (staged[0] / "RUN_STATE.json").read_text()


def test_manifest_content_id_is_unique_and_cross_group_duplicate_fails() -> None:
    rows = synthetic_manifest()
    runner.validate_manifest_rows(rows)
    poisoned = copy.deepcopy(rows)
    poisoned[40]["content_id"] = poisoned[0]["content_id"]
    with pytest.raises(runner.ProtocolViolation, match="content_id"):
        runner.validate_manifest_rows(poisoned)


def test_manifest_source_and_role_are_frozen() -> None:
    rows = synthetic_manifest()
    rows[0]["source"] = "other"
    with pytest.raises(runner.ProtocolViolation, match="source"):
        runner.validate_manifest_rows(rows)


def test_builder_parent_hash_and_metadata_invariants() -> None:
    assert builder.sha256_file(builder.INPUT) == builder.EXPECTED_PARENT_SHA256
    rows = builder.load_parent_rows()
    builder.validate_parent(rows)
    poisoned = copy.deepcopy(rows)
    poisoned[0]["source"] = "other"
    with pytest.raises(ValueError, match="source"):
        builder.validate_parent(poisoned)
    poisoned = copy.deepcopy(rows)
    poisoned[0]["content_id"] = poisoned[1]["content_id"]
    with pytest.raises(ValueError, match="content_id"):
        builder.validate_parent(poisoned)


def test_builder_refuses_to_overwrite_different_artifact(tmp_path: Path) -> None:
    destination = tmp_path / "artifact.bin"
    builder.write_bytes_if_absent_or_identical(destination, b"registered")
    builder.write_bytes_if_absent_or_identical(destination, b"registered")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        builder.write_bytes_if_absent_or_identical(destination, b"drift")


def test_every_registered_auxiliary_artifact_is_hash_locked_and_poison_fails(
    tmp_path: Path,
) -> None:
    specification = {
        "manifest_builder": ("builder.py", "manifest_builder_path", "manifest_builder_sha256"),
        "documentation": ("protocol.md", "documentation_path", "documentation_sha256"),
        "manifest_audit": ("audit.json", "manifest_audit_path", "manifest_audit_sha256"),
        "tests": ("tests.py", "test_path", "test_sha256"),
    }
    implementation: dict[str, str] = {}
    lock_files: dict[str, str] = {}
    for index, (name, (relative, path_key, hash_key)) in enumerate(specification.items()):
        path = tmp_path / relative
        path.write_bytes(f"registered-{index}".encode())
        digest = runner.sha256_file(path)
        implementation[path_key] = relative
        implementation[hash_key] = digest
        lock_files[name] = digest
    paths, hashes = runner.verify_auxiliary_artifacts(
        implementation, lock_files, tmp_path
    )
    assert set(paths) == set(hashes) == set(specification)
    (tmp_path / "audit.json").write_text("poison", encoding="utf-8")
    with pytest.raises(runner.ProtocolViolation, match="manifest_audit hash"):
        runner.verify_auxiliary_artifacts(implementation, lock_files, tmp_path)
    rows = synthetic_manifest()
    rows[0]["role"] = "train"
    with pytest.raises(runner.ProtocolViolation, match="role"):
        runner.validate_manifest_rows(rows)


def test_permutation_is_deterministic_and_preserves_every_group_balance() -> None:
    labels, groups = synthetic_structure()
    first = runner.permuted_labels(labels, groups, replicate=3)
    second = runner.permuted_labels(labels, groups, replicate=3)
    other = runner.permuted_labels(labels, groups, replicate=4)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    for group_id in runner.GROUP_IDS:
        assert Counter(first[groups == group_id].tolist()) == {0: 20, 1: 20}


def test_paired_bootstrap_uses_identical_patch_and_p3_rows() -> None:
    labels, groups = synthetic_structure()
    scores = np.linspace(-2.0, 2.0, len(labels), dtype=np.float64)
    first, interval = runner.paired_bootstrap_delta(
        scores, scores.copy(), labels, groups, replicates=25, seed=91
    )
    second, second_interval = runner.paired_bootstrap_delta(
        scores, scores.copy(), labels, groups, replicates=25, seed=91
    )
    assert np.array_equal(first, np.zeros(25))
    assert interval == (0.0, 0.0)
    assert np.array_equal(first, second)
    assert interval == second_interval


def test_two_sided_auc_blocks_direction_reversal() -> None:
    observed = runner.two_sided_aucs({"a": 0.1, "b": 0.5, "c": 0.9})
    assert observed == {"a": pytest.approx(0.9), "b": 0.5, "c": 0.9}


def test_irreversible_prior_failure_skips_permutation() -> None:
    assert runner.prior_gates_allow_permutation({"a": True, "b": True}) is True
    assert runner.prior_gates_allow_permutation({"a": True, "b": False}) is False
    with pytest.raises(ValueError):
        runner.prior_gates_allow_permutation({})


def test_source_content_hashes_must_be_globally_unique() -> None:
    hashes = [f"{index:064x}" for index in range(240)]
    runner.validate_source_image_hashes(hashes, expected_count=240)
    hashes[-1] = hashes[0]
    with pytest.raises(runner.ProtocolViolation, match="duplicate source-image content"):
        runner.validate_source_image_hashes(hashes, expected_count=240)


def test_codec_negative_control_is_fixed_finite_41d() -> None:
    y, x = np.mgrid[:224, :224]
    rgb = np.stack(
        [x / 223.0, y / 223.0, ((x + y) % 31) / 30.0], axis=-1
    ).astype(np.float32)
    base = np.arange(7, dtype=np.float64)
    first = runner.codec_negative_control_features(rgb, base)
    second = runner.codec_negative_control_features(rgb.copy(), base.copy())
    assert first.shape == (41,)
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)


def test_codec_eight_phase_indices_use_true_transition_coordinate() -> None:
    row, column = np.mgrid[:224, :224]
    luminance = 0.2 * (column >= 1) + 0.2 * (row >= 8)
    rgb = np.repeat(luminance[..., None], 3, axis=2).astype(np.float32)
    features = runner.codec_negative_control_features(
        rgb, np.zeros(7, dtype=np.float64)
    )
    # base7 + four residual summaries*3 = phase block begins at 19.
    horizontal_phase = features[19:27]
    vertical_phase = features[27:35]
    assert int(np.argmax(horizontal_phase)) == 1
    assert int(np.argmax(vertical_phase)) == 0


def test_synthetic_preprocess_produces_registered_shapes_without_manifest_access(
    tmp_path: Path,
) -> None:
    from PIL import Image

    pixels = np.zeros((231, 319, 3), dtype=np.uint8)
    pixels[..., 0] = np.arange(319, dtype=np.uint8)[None, :]
    pixels[..., 1] = np.arange(231, dtype=np.uint8)[:, None]
    path = tmp_path / "synthetic.png"
    Image.fromarray(pixels, mode="RGB").save(path)
    ledger = runner.AccessLedger(authorized=True)
    tensor, base, codec, content_hash = runner.preprocess_image(str(path), ledger)
    assert tuple(tensor.shape) == (3, 224, 224)
    assert base.shape == (7,)
    assert codec.shape == (41,)
    assert len(content_hash) == 64
    assert ledger.image_files_hashed == ledger.image_files_decoded == 1


def test_cublas_workspace_config_is_set_at_module_import() -> None:
    assert runner.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_python_and_numpy_versions_are_part_of_runtime_audit() -> None:
    assert runner.EXPECTED_ENVIRONMENT["python"] == "3.13.2"
    assert runner.EXPECTED_ENVIRONMENT["numpy"] == "2.2.4"
    assert runner.EXPECTED_ENVIRONMENT["cublas_workspace_config"] == ":4096:8"
