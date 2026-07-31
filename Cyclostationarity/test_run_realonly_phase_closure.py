import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_realonly_phase_closure as runner


def passing_real_metrics() -> dict[str, object]:
    metrics: dict[str, object] = {"passed": True}
    for name in runner.REAL_GATE_NAMES:
        metrics[name] = {"passed": True}
    return metrics


class PhaseClosureRunnerIsolationTests(unittest.TestCase):
    def test_locked_protocol_matches_serialized_bank(self):
        protocol = runner.load_protocol(Path("realonly_phase_closure_protocol.json"))
        runner.verify_frozen_definition(protocol)
        self.assertEqual(
            runner.BANK_SHA256,
            protocol["phase_closure_feature_bank"]["serialized_bank_sha256"],
        )
        baseline = runner.feature_cache_definition_sha256(protocol)
        changed = json.loads(json.dumps(protocol))
        changed["preprocessing"]["window"] = "changed-for-test"
        self.assertNotEqual(baseline, runner.feature_cache_definition_sha256(changed))
        changed_bank = json.loads(json.dumps(protocol))
        changed_bank["phase_closure_feature_bank"]["serialized_bank_sha256"] = "0" * 64
        with self.assertRaises(runner.ProtocolViolation):
            runner.verify_frozen_definition(changed_bank)

    def test_default_pass_does_not_validate_or_load_downstream(self):
        calls: list[str] = []

        result = runner.guarded_downstream_dispatch(
            passing_real_metrics(),
            unlock_downstream=False,
            checkpoint_validator=lambda: calls.append("validator"),
            downstream_loader=lambda: calls.append("loader"),
        )

        self.assertIsNone(result)
        self.assertEqual(calls, [])

    def test_each_failed_gate_blocks_checkpoint_and_downstream_loader(self):
        for failed_gate in runner.REAL_GATE_NAMES:
            with self.subTest(failed_gate=failed_gate):
                metrics = passing_real_metrics()
                metrics[failed_gate] = {"passed": False}
                calls: list[str] = []
                with self.assertRaises(runner.RealOnlyGateFailure):
                    runner.guarded_downstream_dispatch(
                        metrics,
                        unlock_downstream=True,
                        checkpoint_validator=lambda: calls.append("validator"),
                        downstream_loader=lambda: calls.append("loader"),
                    )
                self.assertEqual(calls, [])

    def test_explicit_unlock_validates_checkpoint_before_loader(self):
        calls: list[str] = []

        result = runner.guarded_downstream_dispatch(
            passing_real_metrics(),
            unlock_downstream=True,
            checkpoint_validator=lambda: calls.append("validator"),
            downstream_loader=lambda: calls.append("loader") or {"ok": True},
        )

        self.assertEqual(calls, ["validator", "loader"])
        self.assertEqual(result, {"ok": True})

    def test_failed_checkpoint_validation_blocks_loader(self):
        calls: list[str] = []

        def reject() -> None:
            calls.append("validator")
            raise runner.RealOnlyGateFailure("identity mismatch")

        with self.assertRaises(runner.RealOnlyGateFailure):
            runner.guarded_downstream_dispatch(
                passing_real_metrics(),
                unlock_downstream=True,
                checkpoint_validator=reject,
                downstream_loader=lambda: calls.append("loader"),
            )
        self.assertEqual(calls, ["validator"])

    def test_unlock_checkpoint_round_trip_and_identity_tamper(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_path = root / "real.json"
            reference_path = root / "reference.npz"
            checkpoint_path = root / "checkpoint.json"
            metrics_path.write_text(
                '{"passed":true,"threshold":1.25}', encoding="utf-8"
            )
            reference_path.write_bytes(b"reference")
            identities = {"protocol_sha256": "a" * 64, "bank_sha256": "b" * 64}
            runner.write_unlock_checkpoint(
                checkpoint_path,
                real_metrics_path=metrics_path,
                reference_path=reference_path,
                identities=identities,
                real_metrics=passing_real_metrics() | {"threshold": 1.25},
            )
            validated = runner.validate_unlock_checkpoint(
                checkpoint_path,
                expected_identities=identities,
                real_metrics_path=metrics_path,
                reference_path=reference_path,
            )
            self.assertTrue(validated["real_only_passed"])
            metrics_path.write_text('{"passed":false}', encoding="utf-8")
            with self.assertRaises(runner.RealOnlyGateFailure):
                runner.validate_unlock_checkpoint(
                    checkpoint_path,
                    expected_identities=identities,
                    real_metrics_path=metrics_path,
                    reference_path=reference_path,
                )

    def test_keyed_phase_field_is_exact_and_order_independent(self):
        content_a = "0123456789abcdef" * 4
        content_b = "fedcba9876543210" * 4
        first_a = runner._keyed_phase_delta(content_a, 31415)
        first_b = runner._keyed_phase_delta(content_b, 31415)
        second_b = runner._keyed_phase_delta(content_b, 31415)
        second_a = runner._keyed_phase_delta(content_a, 31415)
        np.testing.assert_array_equal(first_a, second_a)
        np.testing.assert_array_equal(first_b, second_b)
        self.assertFalse(np.array_equal(first_a, first_b))
        self.assertEqual(
            hashlib.sha256(first_a.tobytes()).hexdigest(),
            "51e3388b633eb68fdb900d819b773a352dc0fe673bb1a8e43346ecb3745c9c23",
        )

    def test_feature_cache_is_content_and_transform_addressed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "image.png"
            yy, xx = np.mgrid[:270, :260]
            image = np.stack(
                ((xx * 3 + yy) % 256, (yy * 5) % 256, (xx + yy * 2) % 256),
                axis=-1,
            ).astype(np.uint8)
            runner.Image.fromarray(image, mode="RGB").save(image_path)
            content_hash = runner.sha256_file(image_path)
            row = {
                "path": str(image_path),
                "content_sha256": content_hash,
                "source": "synthetic",
                "role": "predictor_gate",
            }
            definition = runner.feature_cache_definition_sha256(
                runner.load_protocol(Path("realonly_phase_closure_protocol.json"))
            )
            verified = runner.verify_declared_image_contents(pd.DataFrame([row]))
            original = runner.feature_artifact(
                row,
                root / "cache",
                definition_sha256=definition,
                verified_identities=verified,
            )
            cached = runner.feature_artifact(
                row,
                root / "cache",
                definition_sha256=definition,
                verified_identities=verified,
            )
            jittered = runner.feature_artifact(
                row,
                root / "cache",
                definition_sha256=definition,
                verified_identities=verified,
                transform="jitter:0.5:31415",
            )
            np.testing.assert_array_equal(original["features"], cached["features"])
            self.assertFalse(np.array_equal(original["features"], jittered["features"]))
            self.assertEqual(len(list((root / "cache").rglob("*.npz"))), 2)

            # A later invocation must verify bytes before returning a cache hit.
            image[0, 0, 0] ^= np.uint8(1)
            runner.Image.fromarray(image, mode="RGB").save(image_path)
            with self.assertRaises(runner.ProtocolViolation):
                runner.verify_declared_image_contents(pd.DataFrame([row]))

    def test_first_unlock_requires_preexisting_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(runner.RealOnlyGateFailure):
                runner.run_pipeline(
                    protocol_path=root / "not-read.json",
                    project_root=root,
                    output=root / "output",
                    unlock_downstream=True,
                )

    def test_second_invocation_carries_preexisting_checkpoint_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            checkpoint = output / "real_only_pass_checkpoint.json"
            checkpoint.write_text('{"preexisting":true}', encoding="utf-8")
            expected_hash = runner.sha256_file(checkpoint)
            captured: dict[str, object] = {}

            def fake_pipeline(**kwargs):
                captured.update(kwargs)
                return passing_real_metrics(), {"deferred_csv_sha256": {}}

            with patch.object(runner, "_run_pipeline", side_effect=fake_pipeline):
                runner.run_pipeline(
                    protocol_path=root / "not-needed-by-fake.json",
                    project_root=root,
                    output=output,
                    unlock_downstream=True,
                )
            self.assertTrue(captured["unlock_downstream"])
            self.assertEqual(captured["startup_checkpoint_sha256"], expected_hash)
            self.assertEqual(runner.sha256_file(checkpoint), expected_hash)

    def test_downstream_cache_identity_uses_actual_image_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "downstream.png"
            image = np.random.default_rng(8).integers(
                0, 256, size=(256, 256, 3), dtype=np.uint8
            )
            runner.Image.fromarray(image, mode="RGB").save(image_path)
            frame = pd.DataFrame(
                {"path": [str(image_path)], "label": ["real"], "S_v1": [0.0]}
            )
            protocol = runner.load_protocol(Path("realonly_phase_closure_protocol.json"))
            definition = runner.feature_cache_definition_sha256(protocol)
            normalizer = runner.pc.RobustMADNormalizer(
                center=np.zeros(len(runner.FEATURE_COLUMNS)),
                scale=np.ones(len(runner.FEATURE_COLUMNS)),
            )
            identity_csv = root / "identity.csv"
            runner._fresh_downstream_scores(
                frame,
                name="synthetic",
                cache_root=root / "cache",
                identity_output=identity_csv,
                definition_sha256=definition,
                normalizer=normalizer,
                selection=(0,),
            )
            identity = pd.read_csv(identity_csv)
            self.assertEqual(identity.loc[0, "content_sha256"], runner.sha256_file(image_path))
            with np.load(next((root / "cache").rglob("*.npz")), allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata_json"].item()))
            expected_identity = runner._artifact_identity(
                {
                    "path": str(image_path),
                    "content_sha256": identity.loc[0, "content_sha256"],
                    "role": "downstream_synthetic",
                },
                "original",
                definition,
            )
            self.assertEqual(metadata["identity"], expected_identity)

    def test_threshold_uses_higher_quantile_and_strict_exceedance(self):
        calibration = pd.DataFrame(
            {
                "source": ["a"] * 20 + ["b"] * 20,
                runner.SCORE: np.r_[np.arange(20.0), np.arange(20.0) + 1.0],
            }
        )
        threshold, by_source = runner.freeze_threshold(calibration, ["a", "b"], 0.95)
        self.assertEqual(threshold, 20.0)
        heldout = pd.DataFrame(
            {
                "source": ["a"] * 20 + ["b"] * 20,
                runner.SCORE: np.r_[np.full(20, 20.0), np.zeros(20)],
            }
        )
        protocol = {
            "real_only_gate": {
                "pass": {
                    "source_balanced_overall_false_positive_rate_at_most": 0.05,
                    "each_source_false_positive_rate_at_most": 0.10,
                    "each_leave_one_source_out_false_positive_rate_at_most": 0.10,
                }
            }
        }
        result = runner.heldout_gate(
            heldout, threshold, by_source, ["a", "b"], protocol
        )
        self.assertEqual(result["fixed_threshold_fpr"]["source_balanced_overall"], 0.0)
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
