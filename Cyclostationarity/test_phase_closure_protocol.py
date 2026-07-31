import json
import hashlib
import unittest
from pathlib import Path

import phase_closure as pc


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "realonly_phase_closure_protocol.json"


class PhaseClosureProtocolConsistencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))

    def test_frozen_bank_matches_module_exactly(self):
        spec = self.protocol["phase_closure_feature_bank"]
        self.assertEqual(spec["group_count"], len(pc.GROUPS))
        self.assertEqual(
            spec["group_names_and_feature_columns"], list(pc.FEATURE_NAMES)
        )
        self.assertEqual(
            spec["triplet_counts_in_group_order"],
            [len(group.triplets) for group in pc.GROUPS],
        )
        audit = pc.frequency_reuse_audit()
        frozen_audit = spec["frequency_reuse_audit"]
        self.assertEqual(
            frozen_audit["unique_signed_bins"], audit["unique_frequency_count"]
        )
        self.assertEqual(
            frozen_audit["maximum_reuse_count"], audit["max_frequency_reuse"]
        )
        self.assertEqual(
            frozen_audit["reuse_histogram_count_to_bins"],
            [list(pair) for pair in audit["reuse_histogram"]],
        )
        payload = [
            {
                "name": group.name,
                "radial_family": group.radial_family,
                "input_scales": list(group.input_scales),
                "angle_relation": group.angle_relation,
                "triplets": [
                    [list(w1), list(w2), list(w3)]
                    for w1, w2, w3 in group.triplets
                ],
            }
            for group in pc.GROUPS
        ]
        observed_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(spec["serialized_bank_sha256"], observed_hash)

    def test_zero_cutoff_and_real_canonical_aggregate_are_frozen(self):
        spec = self.protocol["phase_closure_feature_bank"]
        self.assertEqual(pc.EPSILON, 0.0)
        self.assertEqual(spec["triplet_normalization"]["epsilon"], pc.EPSILON)
        self.assertIn("mean of Re(q)", spec["group_feature"])
        self.assertIn("canonical", spec["group_feature"])

    def test_jitter_and_manual_downstream_unlock_are_frozen(self):
        jitter = self.protocol["phase_jitter"]
        gate = self.protocol["surrogate_gate"]
        downstream = self.protocol["downstream_evaluation"]
        self.assertIn("sqrt(2)", jitter["antisymmetric_phase_field"])
        self.assertEqual(gate["primary_strength"], 0.5)
        self.assertEqual(gate["sensitivity_strength"], 0.25)
        self.assertEqual(gate["seed"], 31415)
        self.assertNotIn("0.375", PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertTrue(downstream["manual_unlock_required_after_pass"])
        self.assertFalse(downstream["pre_gate_file_access_allowed"])


if __name__ == "__main__":
    unittest.main()
