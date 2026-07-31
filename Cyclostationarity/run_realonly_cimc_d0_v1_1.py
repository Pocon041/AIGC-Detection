"""Run the locked CIMC-D0-v1.1 real-only protocol.

The information boundary in this file is deliberate.  Downstream (fake or
Chameleon) metadata are not opened, stat'ed, resolved, hashed, or parsed until
all eight real-only gates have passed.  Merely supplying a downstream path on
the command line does not authorize access to it.

The runner stores raw ``mu``, ``scale``, ``target`` and standardized residual
maps.  This is required because every post-predictor-calibration LOSO fold must
refit the affine innovation calibration from the four retained real sources.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import sys
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = PROJECT_ROOT / "cimc_d0_protocol_v1_1.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "realonly_cimc_d0_v1_1"
DEFAULT_CACHE = PROJECT_ROOT / "outputs" / "cache" / "cimc_d0_v1_1_raw"

SOURCES = ("imagenet", "coco_train", "lsun", "flickr2k_hr", "div2k_train_hr")
SUBBANDS = tuple(
    f"j{level}_{orientation}"
    for level in range(1, 4)
    for orientation in ("D", "H", "V")
)
REVISED_ROLES = (
    "predictor_gate",
    "scale_fit",
    "direction_fit",
    "intervention_gate",
    "reference_fit",
    "threshold_calibration",
    "heldout_real_gate",
)
ROLE_COUNTS = {
    "predictor_gate": 32,
    "scale_fit": 64,
    "direction_fit": 64,
    "intervention_gate": 32,
    "reference_fit": 80,
    "threshold_calibration": 56,
    "heldout_real_gate": 56,
}
DEFERRED_KINDS = frozenset({"genimage", "fake", "chameleon"})
BOOTSTRAP_REPLICATES = 2000
CACHE_VERSION = "CIMC-D0-v1.1-raw-mu-scale-target-q-v1"
EXPECTED_SYNTHETIC_PROBE_SHA256 = (
    "7ad66ff03ca25a4a8143da95ce45188412a4aed405d0e552fd3a1add30f4cbca"
)
EXPECTED_RUNTIME_DEPENDENCY_PATHS = (
    "run_realonly_ccsig_v0.py",
    "cyclo_pilot/csd.py",
    "cyclo_pilot/conditional_tail_scan.py",
    "cyclo_pilot/csd_full_v3.py",
)


class ProtocolViolation(RuntimeError):
    """A frozen definition, registered parent, or access rule was violated."""


class RealGateFailure(RuntimeError):
    """The real-only gate failed; deferred evaluation is forbidden."""


def canonical_path(value: str | Path) -> str:
    absolute = os.path.abspath(os.path.expanduser(str(value)))
    return unicodedata.normalize("NFC", absolute).replace("\\", "/").casefold()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_file_set_sha256(paths: Sequence[str | Path], root: Path) -> tuple[str, dict[str, str]]:
    entries: dict[str, str] = {}
    resolved_root = root.resolve()
    for value in paths:
        path = (root / str(value)).resolve()
        if resolved_root != path and resolved_root not in path.parents:
            raise ProtocolViolation(f"Implementation path leaves project root: {value}")
        relative = path.relative_to(resolved_root).as_posix()
        entries[relative] = sha256_file(path)
    ordered = {key: entries[key] for key in sorted(entries)}
    payload = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return sha256_text(payload), ordered


def canonical_protocol_sha256(protocol: Mapping[str, Any]) -> str:
    """Hash all protocol semantics while excluding only the self-hash value.

    A byte-for-byte file hash cannot be embedded in the file it hashes.  The
    registered protocol therefore canonicalizes its JSON object after setting
    ``implementation.protocol_canonical_sha256_excluding_self`` to null.  No
    other field is excluded.
    """

    normalized = json.loads(json.dumps(protocol, allow_nan=False))
    implementation = normalized.get("implementation")
    if not isinstance(implementation, dict):
        raise ProtocolViolation("Protocol lacks an implementation mapping")
    key = "protocol_canonical_sha256_excluding_self"
    if key not in implementation:
        raise ProtocolViolation("Protocol lacks the registered canonical self-hash field")
    implementation[key] = None
    payload = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return sha256_text(payload)


def write_json(path: str | Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(destination)


def clear_stale_public_results(output: Path) -> None:
    """Remove only final public summaries; immutable/resumable caches remain."""

    for name in (
        "metrics.json",
        "real_only_metrics.json",
        "genimage_metrics.json",
        "genimage_scores.csv",
        "report.md",
        "access_ledger.json",
        "operator_state.npz",
    ):
        (output / name).unlink(missing_ok=True)


@dataclass
class AccessEvent:
    sequence: int
    timestamp_unix: float
    operation: str
    kind: str
    purpose: str
    path_literal_sha256: str
    path_basename: str
    allowed: bool
    reason: str


@dataclass
class AccessLedger:
    """In-memory, append-only audit of every registered external read.

    Deferred path strings are deliberately not canonicalized because even path
    resolution is outside the pre-gate information budget.  The literal path is
    represented by a digest until access becomes authorized.
    """

    events: list[AccessEvent] = field(default_factory=list)
    real_gate_passed: bool = False
    genimage_unlocked: bool = False

    def authorize_downstream(self, *, real_gate_passed: bool, unlock: bool) -> None:
        self.real_gate_passed = bool(real_gate_passed)
        # This executable is deliberately real-only.  A later, separately
        # hash-locked executor owns any registered GenImage development block.
        self.genimage_unlocked = False

    def _allowed(self, kind: str) -> tuple[bool, str]:
        normalized = str(kind).casefold()
        if normalized not in DEFERRED_KINDS:
            return True, "real-only or implementation access"
        return False, "deferred datasets are forbidden in the CIMC-D0 real-only runner"

    def register(
        self,
        path: str | Path,
        *,
        operation: str,
        kind: str,
        purpose: str,
    ) -> None:
        literal = str(path)
        allowed, reason = self._allowed(kind)
        deferred_denied = str(kind).casefold() in DEFERRED_KINDS and not allowed
        event = AccessEvent(
            sequence=len(self.events),
            timestamp_unix=time.time(),
            operation=str(operation),
            kind=str(kind),
            purpose=str(purpose),
            path_literal_sha256=(
                "not-computed-before-authorization"
                if deferred_denied
                else sha256_text(literal)
            ),
            path_basename=("<deferred-redacted>" if deferred_denied else Path(literal).name),
            allowed=allowed,
            reason=reason,
        )
        self.events.append(event)
        if not allowed:
            raise ProtocolViolation(
                f"Deferred {kind} access denied before I/O ({operation}, {purpose}): {reason}"
            )

    def to_dict(self) -> dict[str, object]:
        first_deferred = next(
            (event.sequence for event in self.events if event.kind.casefold() in DEFERRED_KINDS),
            None,
        )
        denied = sum(not event.allowed for event in self.events)
        return {
            "real_gate_passed": self.real_gate_passed,
            "genimage_unlocked": self.genimage_unlocked,
            "event_count": len(self.events),
            "denied_count": int(denied),
            "first_deferred_event_sequence": first_deferred,
            "events": [asdict(event) for event in self.events],
        }


def ledger_sha256_file(
    path: str | Path, ledger: AccessLedger, *, kind: str, purpose: str
) -> str:
    ledger.register(path, operation="sha256", kind=kind, purpose=purpose)
    return sha256_file(path)


def ledger_read_json(
    path: str | Path, ledger: AccessLedger, *, kind: str, purpose: str
) -> dict[str, Any]:
    ledger.register(path, operation="read_json", kind=kind, purpose=purpose)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ledger_read_csv(
    path: str | Path, ledger: AccessLedger, *, kind: str, purpose: str
) -> pd.DataFrame:
    ledger.register(path, operation="read_csv", kind=kind, purpose=purpose)
    return pd.read_csv(path)


def _require_close(actual: float, expected: float, name: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12):
        raise ProtocolViolation(f"CIMC-D0-v1.1 frozen value changed: {name}")


def validate_locked_protocol(protocol: Mapping[str, Any]) -> None:
    if protocol.get("short_name") != "CIMC-D0-v1.1":
        raise ProtocolViolation("Unexpected protocol short name")
    if protocol.get("locked") is not True:
        raise ProtocolViolation("CIMC-D0-v1.1 must be locked before image access")
    if protocol.get("claim_boundary", {}).get("fake_access_before_real_gate") is not False:
        raise ProtocolViolation("Deferred-access boundary changed")
    if protocol.get("claim_boundary", {}).get("dda_coco") != "disabled":
        raise ProtocolViolation("DDA-COCO must remain disabled")
    if int(protocol["preprocessing"]["image_size"]) != 256:
        raise ProtocolViolation("Input resolution changed")
    detector = protocol["preprocessing"]["detector_swt"]
    if (
        detector.get("family") != "sym4"
        or int(detector.get("levels", -1)) != 3
        or detector.get("norm") is not True
        or int(detector.get("boundary_exclusion", -1)) != 32
        or tuple(map(int, detector.get("map_shape", ()))) != (9, 192, 192)
    ):
        raise ProtocolViolation("Frozen detector SWT definition changed")
    expected_counts = {key: int(value) for key, value in ROLE_COUNTS.items()}
    observed_counts = {
        str(key): int(value) for key, value in protocol["data_roles_per_source"].items()
    }
    if observed_counts != expected_counts:
        raise ProtocolViolation("Frozen per-source role counts changed")
    features = protocol["features"]
    if int(features["dimension"]) != 19:
        raise ProtocolViolation("Feature dimension changed")
    _require_close(features["residual_square_clip"], 16.0, "residual clip")
    if int(features["local_window"]) != 16 or int(features["local_window_stride"]) != 1:
        raise ProtocolViolation("Local-energy window changed")
    if features.get("local_quantile_method") != "linear":
        raise ProtocolViolation("Local-energy quantile method changed")
    _require_close(features["scale_tail_threshold"], 2.5, "tail threshold")
    shifts = tuple(tuple(map(int, row)) for row in features["cross_scale_control_shifts_yx"])
    expected_shifts = (
        (-24, 0), (24, 0), (0, -24), (0, 24),
        (-24, -24), (-24, 24), (24, -24), (24, 24),
    )
    if shifts != expected_shifts:
        raise ProtocolViolation("Cross-scale control shifts changed")
    interventions = protocol["input_domain_interventions"]
    if (
        interventions.get("detector_independent") is not True
        or interventions.get("perfect_reconstruction") is not True
        or interventions.get("boundary") != "reflect"
        or interventions.get("critical_sampling") is not False
        or interventions.get("checkerboard_audit_required") is not True
        or "undecimated Gaussian-Laplacian" not in str(interventions.get("basis", ""))
    ):
        raise ProtocolViolation("Registered input-domain intervention basis changed")
    gamut = interventions.get("gamut_composition", {})
    if (
        gamut.get("mode") != "smooth bounded residual composition"
        or gamut.get("hard_clipping_for_mechanism_rays") is not False
    ):
        raise ProtocolViolation("Mechanism-ray gamut composition changed")
    _require_close(gamut.get("epsilon"), 1.0 / 255.0, "smooth gamut epsilon")
    _require_close(
        interventions["fine_detail_loss"]["fit_strength"], 0.35,
        "fine-detail fit strength",
    )
    _require_close(
        interventions["fine_detail_loss"]["gate_strength"], 0.20,
        "fine-detail gate strength",
    )
    _require_close(
        interventions["cross_scale_rotation"]["fit_rotation_sine_squared"], 0.25,
        "cross-scale rotation fit fraction",
    )
    _require_close(
        interventions["cross_scale_rotation"]["gate_rotation_sine_squared"], 0.125,
        "cross-scale rotation gate fraction",
    )
    gates = protocol["real_only_gates"]
    predictor_gate = gates["predictor"]
    if (
        int(predictor_gate.get("bootstrap_replicates", -1)) != BOOTSTRAP_REPLICATES
        or predictor_gate.get("bootstrap_ci")
        != "two-sided percentile [0.025,0.975] using numpy quantile method linear"
        or predictor_gate.get("bootstrap_decision") != "strict upper endpoint < 0"
    ):
        raise ProtocolViolation("Predictor bootstrap contract changed")
    frozen = {
        ("numerics", "identity_reconstruction_max_error"): 1e-10,
        ("numerics", "invalid_feature_rate"): 0.0,
        ("numerics", "maximum_hard_clipping_fraction"): 0.0,
        ("numerics", "maximum_synthetic_period2_phase_peak"): 0.03,
        ("numerics", "maximum_translation_phase_relative_l2"): 2e-12,
        ("numerics", "minimum_source_balanced_median_response_norm_retention"): 0.85,
        ("numerics", "maximum_source_balanced_q95_relative_response_distortion"): 0.40,
        ("numerics", "minimum_valid_crop_score_spearman"): 0.90,
        ("ray", "minimum_retained_norm"): 0.25,
        ("ray", "minimum_cross_source_cosine"): 0.50,
        ("ray", "maximum_squared_benign_nuisance_projection"): 0.90,
        ("ray", "two_ray_maximum_gram_condition"): 100.0,
        ("ray", "two_ray_minimum_effective_rank"): 1.25,
        ("intervention", "minimum_auroc_each_admitted_ray"): 0.80,
        ("threshold", "source_quantile"): 0.95,
        ("heldout", "maximum_source_balanced_overall_fpr"): 0.05,
        ("heldout", "maximum_each_source_fpr"): 0.10,
        ("full_refit_post_predictor_calibration_loso", "maximum_each_heldout_source_fpr"): 0.10,
        ("benign_stress", "maximum_jpeg95_fpr"): 0.15,
        ("benign_stress", "maximum_resize0875_fpr"): 0.15,
    }
    for (section, key), expected in frozen.items():
        _require_close(gates[section][key], expected, f"gate {section}.{key}")
    if gates["numerics"].get("real_image_period2_phase_peak") != "report only":
        raise ProtocolViolation("Natural-image period-two audit must remain report-only")
    if gates["threshold"]["quantile_method"] != "higher":
        raise ProtocolViolation("Threshold quantile method changed")
    if (
        gates["threshold"].get("decision_operator") != ">"
        or gates["threshold"].get("tie_role") != "normal"
    ):
        raise ProtocolViolation("Threshold tie rule changed")
    if int(gates["intervention"]["minimum_admitted_rays"]) != 1:
        raise ProtocolViolation("Minimum admitted-ray count changed")
    implementation = protocol.get("implementation", {})
    expected_tests = (
        "test_conditional_innovation_cone.py",
        "test_input_domain_interventions.py",
        "test_run_realonly_cimc_d0_v1_1.py",
    )
    if tuple(implementation.get("tests", ())) != expected_tests:
        raise ProtocolViolation("Registered implementation test set changed")
    for key in (
        "feature_module_sha256",
        "intervention_module_sha256",
        "runner_sha256",
        "protocol_markdown_sha256",
        "tests_sha256",
    ):
        if not isinstance(implementation.get(key), str) or not str(
            implementation[key]
        ).casefold().strip() or not all(
            character in "0123456789abcdef"
            for character in str(implementation[key]).casefold()
        ) or len(str(implementation[key])) != 64:
            raise ProtocolViolation(f"Locked protocol lacks a valid {key}")
    dependencies = implementation.get("runtime_dependencies")
    if not isinstance(dependencies, Mapping) or tuple(sorted(dependencies)) != tuple(
        sorted(EXPECTED_RUNTIME_DEPENDENCY_PATHS)
    ):
        raise ProtocolViolation("Locked runtime dependency set changed")
    for relative, digest in dependencies.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ProtocolViolation(f"Invalid runtime dependency SHA256: {relative}")
    expected_protocol_hash = implementation.get(
        "protocol_canonical_sha256_excluding_self"
    )
    if (
        not isinstance(expected_protocol_hash, str)
        or len(expected_protocol_hash) != 64
        or any(character not in "0123456789abcdef" for character in expected_protocol_hash)
    ):
        raise ProtocolViolation("Locked protocol lacks a valid canonical self-hash")
    observed_protocol_hash = canonical_protocol_sha256(protocol)
    if observed_protocol_hash != expected_protocol_hash:
        raise ProtocolViolation(
            "Locked protocol canonical SHA256 mismatch: "
            f"{observed_protocol_hash} != {expected_protocol_hash}"
        )


def read_locked_protocol(path: Path, ledger: AccessLedger) -> dict[str, Any]:
    protocol = ledger_read_json(path, ledger, kind="implementation", purpose="protocol")
    validate_locked_protocol(protocol)
    return protocol


def verify_real_parents(
    protocol: Mapping[str, Any], ledger: AccessLedger, project_root: Path
) -> dict[str, str]:
    parents = protocol["parents"]
    paths = {
        "predictor": project_root / str(parents["predictor"]),
        "real_manifest": project_root / str(parents["real_manifest"]),
        "real_manifest_audit": project_root / str(parents["real_manifest_audit"]),
    }
    predictor_hash = ledger_sha256_file(
        paths["predictor"], ledger, kind="real", purpose="frozen predictor parent"
    )
    manifest_hash = ledger_sha256_file(
        paths["real_manifest"], ledger, kind="real", purpose="frozen real manifest parent"
    )
    if predictor_hash.casefold() != str(parents["predictor_sha256"]).casefold():
        raise ProtocolViolation("Frozen V4 predictor SHA256 mismatch")
    if manifest_hash.casefold() != str(parents["real_manifest_sha256"]).casefold():
        raise ProtocolViolation("Frozen real manifest SHA256 mismatch")
    audit = ledger_read_json(
        paths["real_manifest_audit"], ledger, kind="real", purpose="real manifest audit"
    )
    if str(audit.get("manifest_sha256", "")).casefold() != manifest_hash.casefold():
        raise ProtocolViolation("Manifest audit does not bind the frozen real manifest")
    if int(audit.get("cross_role_exact_content_overlap", -1)) != 0:
        raise ProtocolViolation("Parent real manifest has cross-role exact overlap")
    if int(audit.get("cross_role_phash_distance_at_most_2_overlap", -1)) != 0:
        raise ProtocolViolation("Parent real manifest has cross-role pHash overlap")
    return {
        "predictor_path": str(paths["predictor"]),
        "predictor_sha256": predictor_hash,
        "real_manifest_path": str(paths["real_manifest"]),
        "real_manifest_sha256": manifest_hash,
        "real_manifest_audit_path": str(paths["real_manifest_audit"]),
        "real_manifest_audit_sha256": sha256_file(paths["real_manifest_audit"]),
    }


def verify_implementation_parents(
    protocol: Mapping[str, Any], ledger: AccessLedger, project_root: Path
) -> dict[str, object]:
    implementation = protocol["implementation"]
    registered = {
        "feature_module": str(implementation["feature_module"]),
        "intervention_module": str(implementation["intervention_module"]),
        "runner": str(implementation["runner"]),
        "protocol_markdown": str(implementation["protocol_markdown"]),
    }
    observed: dict[str, str] = {}
    for name, relative in registered.items():
        path = project_root / relative
        observed[name] = ledger_sha256_file(
            path,
            ledger,
            kind="implementation",
            purpose=f"locked {name}",
        )
        expected = str(implementation[f"{name}_sha256"])
        if observed[name].casefold() != expected.casefold():
            raise ProtocolViolation(
                f"Locked {name} SHA256 mismatch: {observed[name]} != {expected}"
            )
    dependency_observed: dict[str, str] = {}
    for relative in EXPECTED_RUNTIME_DEPENDENCY_PATHS:
        path = project_root / relative
        dependency_observed[relative] = ledger_sha256_file(
            path,
            ledger,
            kind="implementation",
            purpose="locked runtime dependency",
        )
        expected = str(implementation["runtime_dependencies"][relative])
        if dependency_observed[relative].casefold() != expected.casefold():
            raise ProtocolViolation(
                f"Locked runtime dependency SHA256 mismatch: {relative}"
            )
    tests = tuple(map(str, implementation["tests"]))
    for relative in tests:
        ledger.register(
            project_root / relative,
            operation="sha256",
            kind="implementation",
            purpose="locked test set",
        )
    tests_hash, test_files = canonical_file_set_sha256(tests, project_root)
    if tests_hash.casefold() != str(implementation["tests_sha256"]).casefold():
        raise ProtocolViolation("Locked canonical test-set SHA256 mismatch")
    return {
        "files": observed,
        "runtime_dependencies": dependency_observed,
        "test_files": test_files,
        "tests_canonical_sha256": tests_hash,
        "tests_hash_rule": (
            "relative paths sorted; payload={path:file_sha256}; "
            "json.dumps(sort_keys=True,separators=(',',':')); SHA256"
        ),
    }


def _hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _cross_role_near_duplicate_count(frame: pd.DataFrame, maximum_distance: int = 2) -> int:
    rows = [
        (str(row.role), str(row.phash64).strip().casefold())
        for row in frame[["role", "phash64"]].itertuples(index=False)
    ]
    count = 0
    for index, (left_role, left_hash) in enumerate(rows):
        for right_index in range(index + 1, len(rows)):
            right_role, right_hash = rows[right_index]
            if left_role != right_role and _hamming_hex(left_hash, right_hash) <= maximum_distance:
                count += 1
    return count


def build_revised_real_manifest(parent: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    required = {
        "path", "source", "role", "label", "content_sha256", "phash64", "selection_order"
    }
    missing = required - set(parent.columns)
    if missing:
        raise ProtocolViolation(f"Real manifest lacks columns: {sorted(missing)}")
    frame = parent.copy()
    for column in ("path", "source", "role", "label", "content_sha256", "phash64"):
        frame[column] = frame[column].astype(str).str.strip()
    if not frame["label"].str.casefold().eq("real").all():
        raise ProtocolViolation("Real manifest contains a non-real row")
    if set(frame["source"]) != set(SOURCES):
        raise ProtocolViolation(f"Real source set changed: {sorted(frame['source'].unique())}")
    if frame["path"].map(canonical_path).duplicated().any():
        raise ProtocolViolation("Real manifest repeats a normalized path")
    hashes = frame["content_sha256"].str.casefold()
    if (~hashes.str.fullmatch(r"[0-9a-f]{64}")).any() or hashes.duplicated().any():
        raise ProtocolViolation("Malformed or duplicated real content SHA256")
    phashes = frame["phash64"].str.casefold()
    if (~phashes.str.fullmatch(r"[0-9a-f]{16}")).any():
        raise ProtocolViolation("Malformed real pHash64")

    blocks: list[pd.DataFrame] = []
    parent_mapping = {
        "predictor_gate": "predictor_gate",
        "patch_calibration": "reference_fit",
        "threshold_calibration": "threshold_calibration",
        "heldout_gate": "heldout_real_gate",
    }
    for source in SOURCES:
        source_frame = frame.loc[frame["source"].eq(source)]
        for old_role, new_role in parent_mapping.items():
            selected = source_frame.loc[source_frame["role"].eq(old_role)].sort_values(
                ["selection_order", "path"], kind="mergesort"
            ).copy()
            expected = ROLE_COUNTS[new_role]
            if len(selected) != expected:
                raise ProtocolViolation(f"{source}/{old_role}: {len(selected)} != {expected}")
            selected["parent_role"] = old_role
            selected["role"] = new_role
            selected["role_rank"] = np.arange(expected)
            blocks.append(selected)
        density = source_frame.loc[source_frame["role"].eq("density_reference")].sort_values(
            ["selection_order", "path"], kind="mergesort"
        ).copy()
        if len(density) != 160:
            raise ProtocolViolation(f"{source}/density_reference: {len(density)} != 160")
        for start, stop, role in (
            (0, 64, "scale_fit"),
            (64, 128, "direction_fit"),
            (128, 160, "intervention_gate"),
        ):
            selected = density.iloc[start:stop].copy()
            selected["parent_role"] = "density_reference"
            selected["role"] = role
            selected["role_rank"] = np.arange(stop - start)
            blocks.append(selected)
    revised = pd.concat(blocks, ignore_index=True)
    revised["content_sha256"] = revised["content_sha256"].str.casefold()
    revised["phash64"] = revised["phash64"].str.casefold()
    if revised["content_sha256"].duplicated().any():
        raise ProtocolViolation("Revised roles are not content-disjoint")
    counts = revised.groupby(["source", "role"]).size()
    for source in SOURCES:
        for role, expected in ROLE_COUNTS.items():
            observed = int(counts.get((source, role), 0))
            if observed != expected:
                raise ProtocolViolation(f"Revised {source}/{role}: {observed} != {expected}")
    near = _cross_role_near_duplicate_count(revised, 2)
    if near:
        raise ProtocolViolation(f"Revised roles contain {near} cross-role pHash pairs at distance <=2")
    revised = revised.sort_values(["source", "role", "role_rank"], kind="mergesort").reset_index(drop=True)
    audit = {
        "sources": list(SOURCES),
        "roles": list(REVISED_ROLES),
        "counts": {
            f"{source}|{role}": int(counts.get((source, role), 0))
            for source in SOURCES for role in REVISED_ROLES
        },
        "path_duplicates": 0,
        "content_sha256_duplicates": 0,
        "cross_role_phash_distance_at_most_2_overlap": 0,
        "density_split_rule": "per-source stable sort by selection_order,path; ranks 0:64,64:128,128:160",
    }
    return revised, audit


def load_and_verify_revised_manifest(
    parent_path: str | Path,
    ledger: AccessLedger,
) -> tuple[pd.DataFrame, dict[str, object]]:
    parent = ledger_read_csv(parent_path, ledger, kind="real", purpose="real manifest rows")
    revised, audit = build_revised_real_manifest(parent)
    # Verify file bytes only for the selected real-only registry.  This occurs
    # before any image decode and never touches a deferred path.
    mismatches: list[str] = []
    for row in revised.to_dict("records"):
        path = str(row["path"])
        observed = ledger_sha256_file(path, ledger, kind="real", purpose=f"verify {row['role']}")
        if observed.casefold() != str(row["content_sha256"]).casefold():
            mismatches.append(path)
            if len(mismatches) >= 5:
                break
    if mismatches:
        raise ProtocolViolation(f"Stale real content hashes: {mismatches}")
    audit["verified_file_count"] = int(len(revised))
    return revised, audit


def load_predictor(checkpoint: Path, device: str) -> object:
    module = importlib.import_module("cyclo_pilot.conditional_tail_scan")
    loader = module.load_full_map_predictor_checkpoint
    return loader(checkpoint, PROJECT_ROOT, device=device)


def decode_path(path: Path, predictor: object, resolution: int = 256) -> tuple[np.ndarray, np.ndarray]:
    # Reuse the registered CCSIG decoder so detector preprocessing cannot drift.
    module = importlib.import_module("run_realonly_ccsig_v0")
    return module._decode_wavelet(path, predictor, resolution)


def decode_luma(luma: NDArray[np.float64], predictor: object, resolution: int = 256) -> tuple[np.ndarray, np.ndarray]:
    csd = importlib.import_module("cyclo_pilot.csd")
    values = np.asarray(luma, dtype=np.float64)
    if values.shape != (resolution, resolution):
        raise ValueError(f"luma must be {resolution}x{resolution}, got {values.shape}")
    bands = csd.swt_subbands(values, csd.CSDPatchConfig(resolution=resolution))
    if tuple(row[0] for row in bands) != tuple(predictor.subband_names):
        raise ProtocolViolation("Runtime SWT subband order differs from checkpoint")
    start = int(predictor.source_start)
    stop = resolution - start
    contexts = np.stack([row[1][start:stop, start:stop] for row in bands]).astype(np.float32)
    targets = np.stack([row[2][start:stop, start:stop] for row in bands]).astype(np.float32)
    return contexts, targets


def infer_raw_batch(
    decoded: Sequence[tuple[np.ndarray, np.ndarray]],
    predictor: object,
    inference_batch_size: int,
) -> list[dict[str, np.ndarray]]:
    """Capture raw outputs from the registered CCSIG inference in one pass."""

    import torch

    registered = importlib.import_module("run_realonly_ccsig_v0")._infer_decoded_batch
    captured: list[tuple[np.ndarray, np.ndarray]] = []

    def hook(_module: object, _inputs: object, outputs: object) -> None:
        mean, scale = outputs
        captured.append(
            (
                mean.detach().float().cpu().numpy(),
                scale.detach().float().cpu().numpy(),
            )
        )

    handle = predictor.model.register_forward_hook(hook)
    try:
        registered_artifacts = registered(decoded, predictor, inference_batch_size)
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Registered inference produced no captured model outputs")
    mean = np.concatenate([row[0] for row in captured], axis=0)
    scale = np.concatenate([row[1] for row in captured], axis=0)
    target = np.concatenate([row[1] for row in decoded], axis=0)
    radius = int(predictor.model.receptive_radius)
    if radius:
        valid = np.s_[..., radius:-radius, radius:-radius]
        mean, scale, target = mean[valid], scale[valid], target[valid]
    expected = (len(decoded) * 9, 192, 192)
    if mean.shape != expected or scale.shape != expected or target.shape != expected:
        raise RuntimeError(f"Unexpected raw map shape: {mean.shape}, {scale.shape}, {target.shape}")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
        raise RuntimeError("Predictor scale is nonfinite or nonpositive")
    q = (target.astype(np.float64) - mean.astype(np.float64)) / scale.astype(np.float64)
    results: list[dict[str, np.ndarray]] = []
    target_mean = predictor.model.target_mean.detach().cpu().numpy().astype(np.float64)
    target_scale = predictor.model.target_scale.detach().cpu().numpy().astype(np.float64)
    for image_index, registered_artifact in enumerate(registered_artifacts):
        selected = slice(9 * image_index, 9 * (image_index + 1))
        observed_q = np.asarray(registered_artifact["conditional"], dtype=np.float64)
        if not np.allclose(q[selected], observed_q, rtol=2e-6, atol=2e-6):
            raise RuntimeError("Captured raw maps do not reproduce registered standardized residuals")
        artifact = {
            "mu": mean[selected].astype(np.float32),
            "scale": scale[selected].astype(np.float32),
            "target": target[selected].astype(np.float32),
            "q": q[selected].astype(np.float32),
            "unconditional_q": np.asarray(registered_artifact["unconditional"], dtype=np.float32),
            "target_mean": target_mean.astype(np.float32),
            "target_scale": target_scale.astype(np.float32),
        }
        if not all(np.all(np.isfinite(value)) for value in artifact.values()):
            raise RuntimeError("Nonfinite raw CIMC artifact")
        results.append(artifact)
    return results


def artifact_fingerprint(
    row: Mapping[str, object], variant: Mapping[str, object], checkpoint_sha256: str
) -> str:
    identity = {
        "cache_version": CACHE_VERSION,
        "content_sha256": str(row["content_sha256"]).casefold(),
        "variant": dict(variant),
        "checkpoint_sha256": str(checkpoint_sha256).casefold(),
    }
    return sha256_text(json.dumps(identity, sort_keys=True, separators=(",", ":")))


def artifact_path(cache_root: Path, fingerprint: str) -> Path:
    return cache_root / fingerprint[:2] / f"{fingerprint}.npz"


def write_raw_artifact(
    path: Path,
    fingerprint: str,
    artifact: Mapping[str, np.ndarray],
    variant_report: Mapping[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        temporary,
        cache_version=np.asarray(CACHE_VERSION),
        fingerprint=np.asarray(fingerprint),
        variant_report_json=np.asarray(
            json.dumps(variant_report, sort_keys=True, separators=(",", ":"), allow_nan=False)
        ),
        **{key: np.asarray(value) for key, value in artifact.items()},
    )
    temporary.replace(path)


def load_raw_artifact(path: Path, fingerprint: str) -> dict[str, Any]:
    required = {
        "cache_version", "fingerprint", "variant_report_json", "mu", "scale", "target", "q",
        "unconditional_q", "target_mean", "target_scale",
    }
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != required:
            raise ProtocolViolation(f"Raw cache keys changed: {sorted(set(payload.files) ^ required)}")
        if str(payload["cache_version"].item()) != CACHE_VERSION:
            raise ProtocolViolation("Raw cache version mismatch")
        if str(payload["fingerprint"].item()) != fingerprint:
            raise ProtocolViolation("Raw cache fingerprint mismatch")
        result: dict[str, Any] = {
            key: np.asarray(payload[key])
            for key in required - {"cache_version", "fingerprint", "variant_report_json"}
        }
        result["variant_report"] = json.loads(str(payload["variant_report_json"].item()))
    expected_map = (9, 192, 192)
    for key in ("mu", "scale", "target", "q", "unconditional_q"):
        if result[key].shape != expected_map:
            raise ProtocolViolation(f"Raw cache {key} shape changed: {result[key].shape}")
    if result["target_mean"].shape != (9,) or result["target_scale"].shape != (9,):
        raise ProtocolViolation("Raw cache marginal statistics shape changed")
    arrays = [value for key, value in result.items() if key != "variant_report"]
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise ProtocolViolation("Raw cache contains nonfinite values")
    if np.any(result["scale"] <= 0.0) or np.any(result["target_scale"] <= 0.0):
        raise ProtocolViolation("Raw cache contains nonpositive scales")
    reproduced = (result["target"] - result["mu"]) / result["scale"]
    if not np.allclose(reproduced, result["q"], rtol=3e-5, atol=3e-5):
        raise ProtocolViolation("Raw cache q is inconsistent with mu/scale/target")
    return result


@dataclass(frozen=True)
class VariantSpec:
    name: str
    kind: Literal[
        "original", "fine_loss", "fine_excess", "cross_scale_rotation", "jpeg", "resize"
    ]
    strength: float | None = None
    quality: int | None = None
    resize_scale: float | None = None

    def identity(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "strength": self.strength,
            "quality": self.quality,
            "resize_scale": self.resize_scale,
        }


def variant_runtime_identity(variant: VariantSpec) -> dict[str, object]:
    import pywt
    import torch
    from PIL import __version__ as pillow_version

    identity = variant.identity()
    identity["csd_preprocessing_sha256"] = sha256_file(PROJECT_ROOT / "cyclo_pilot" / "csd.py")
    identity["full_map_model_sha256"] = sha256_file(
        PROJECT_ROOT / "cyclo_pilot" / "csd_full_v3.py"
    )
    identity["checkpoint_loader_sha256"] = sha256_file(
        PROJECT_ROOT / "cyclo_pilot" / "conditional_tail_scan.py"
    )
    identity["registered_inference_sha256"] = sha256_file(
        PROJECT_ROOT / "run_realonly_ccsig_v0.py"
    )
    identity["numpy_version"] = np.__version__
    identity["torch_version"] = torch.__version__
    identity["pywavelets_version"] = pywt.__version__
    identity["pillow_version"] = str(pillow_version)
    if variant.kind in {"fine_loss", "fine_excess", "cross_scale_rotation"}:
        identity["intervention_module_sha256"] = sha256_file(
            PROJECT_ROOT / "cyclo_pilot" / "input_domain_interventions.py"
        )
    return identity


ORIGINAL = VariantSpec("original", "original")
FINE_LOSS_FIT = VariantSpec("fine_loss_fit035", "fine_loss", strength=0.35)
FINE_EXCESS_FIT = VariantSpec("fine_excess_fit035", "fine_excess", strength=0.35)
ROTATION_FIT = VariantSpec("cross_scale_rotation_fit025", "cross_scale_rotation", strength=0.25)
FINE_LOSS_GATE = VariantSpec("fine_loss_gate020", "fine_loss", strength=0.20)
ROTATION_GATE = VariantSpec("cross_scale_rotation_gate0125", "cross_scale_rotation", strength=0.125)
JPEG95 = VariantSpec("jpeg95", "jpeg", quality=95)
JPEG75 = VariantSpec("jpeg75", "jpeg", quality=75)
RESIZE0875 = VariantSpec("resize0875", "resize", resize_scale=0.875)


def _jpeg_roundtrip_luma(luma: np.ndarray, quality: int) -> np.ndarray:
    from io import BytesIO
    from PIL import Image

    values = np.clip(np.asarray(luma, dtype=np.float64), 0.0, 1.0)
    encoded = np.rint(values * 255.0).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(encoded, mode="L").save(
        buffer,
        format="JPEG",
        quality=int(quality),
        optimize=False,
        progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        result = np.asarray(decoded.convert("L"), dtype=np.float64) / 255.0
    return result


def _resize_roundtrip_luma(luma: np.ndarray, scale: float) -> np.ndarray:
    from PIL import Image

    values = np.clip(np.asarray(luma, dtype=np.float64), 0.0, 1.0)
    height, width = values.shape
    target = (int(round(width * scale)), int(round(height * scale)))
    if min(target) < 1:
        raise ValueError("resize scale produces an empty image")
    image = Image.fromarray(values.astype(np.float32), mode="F")
    small = image.resize(target, resample=Image.Resampling.BICUBIC)
    restored = small.resize((width, height), resample=Image.Resampling.BICUBIC)
    return np.clip(np.asarray(restored, dtype=np.float64), 0.0, 1.0)


def apply_variant(luma: np.ndarray, variant: VariantSpec) -> tuple[np.ndarray, dict[str, object]]:
    values = np.asarray(luma, dtype=np.float64)
    if variant.kind == "original":
        return values, {
            "kind": "original",
            "identity_reconstruction": {"max_abs_error": 0.0, "rmse": 0.0},
            "clipping": {"applied": False, "fraction": 0.0},
        }
    if variant.kind == "jpeg":
        output = _jpeg_roundtrip_luma(values, int(variant.quality))
        return output, {
            "kind": variant.name,
            "quality": int(variant.quality),
            "identity_reconstruction": {"max_abs_error": 0.0, "rmse": 0.0},
            "clipping": {"applied": False, "fraction": 0.0},
        }
    if variant.kind == "resize":
        output = _resize_roundtrip_luma(values, float(variant.resize_scale))
        return output, {
            "kind": variant.name,
            "resize_scale": float(variant.resize_scale),
            "identity_reconstruction": {"max_abs_error": 0.0, "rmse": 0.0},
            "clipping": {"applied": False, "fraction": 0.0},
        }
    module = importlib.import_module("cyclo_pilot.input_domain_interventions")
    kwargs = {
        "levels": 3,
        "boundary": "reflect",
        # None is the registered smooth bounded residual composition.  Passing
        # (0,1) would select the forbidden hard-clip numeric control.
        "clip_range": None,
    }
    if variant.kind == "fine_loss":
        result = module.suppress_fine_and_middle(
            values, strength=float(variant.strength), **kwargs
        )
    elif variant.kind == "fine_excess":
        result = module.amplify_fine_and_middle(
            values, strength=float(variant.strength), **kwargs
        )
    elif variant.kind == "cross_scale_rotation":
        result = module.redistribute_cross_scale_energy(
            values,
            fraction=float(variant.strength),
            source_level=1,
            target_level=2,
            **kwargs,
        )
    else:  # pragma: no cover - Literal plus explicit cases make this defensive.
        raise ValueError(f"Unknown variant kind: {variant.kind}")
    report = dict(result.report)
    range_report = report.get("range_composition", {})
    expected_eligible = variant.kind != "fine_excess"
    if (
        range_report.get("mode") != "smooth_gamut"
        or float(range_report.get("hard_clip_fraction", math.inf)) != 0.0
        or range_report.get("mechanism_ray_eligible") is not expected_eligible
        or range_report.get("output_within_unit_interval") is not True
    ):
        raise ProtocolViolation(
            f"{variant.name} did not use its registered smooth-gamut eligibility"
        )
    return np.asarray(result.image, dtype=np.float64), report


def synthetic_numeric_audit(protocol: Mapping[str, Any]) -> dict[str, object]:
    """Run the hash-locked, data-independent phase audit for both candidates."""

    module = importlib.import_module("cyclo_pilot.input_domain_interventions")
    probe = module.synthetic_natural_style_probe()
    specification = module.synthetic_probe_specification()
    if specification.get("output_sha256_float64") != EXPECTED_SYNTHETIC_PROBE_SHA256:
        raise ProtocolViolation("Synthetic natural-style probe SHA256 changed")
    if specification.get("uses_rng") is not False or specification.get("seed") is not None:
        raise ProtocolViolation("Synthetic phase probe must remain analytic and RNG-free")
    loss = module.suppress_fine_and_middle(
        probe, strength=0.35, levels=3, boundary="reflect", clip_range=None
    )
    rotation = module.redistribute_cross_scale_energy(
        probe,
        fraction=0.25,
        source_level=1,
        target_level=2,
        levels=3,
        boundary="reflect",
        clip_range=None,
    )
    outputs = {"fine_detail_loss": loss, "cross_scale_rotation": rotation}
    candidate_records: dict[str, object] = {}
    period2_values: list[float] = []
    for name, result in outputs.items():
        range_report = result.report["range_composition"]
        period2 = float(range_report["bounded_period2_phase_peak"]["maximum"])
        period2_values.append(period2)
        if name == "fine_detail_loss":
            translation = module.translation_phase_audit(
                probe,
                intervention="fine_loss",
                strength=0.35,
                shift_yx=(1, 1),
                boundary="reflect",
                transform="laplacian",
                crop_margin=16,
            )
        else:
            translation = module.translation_phase_audit(
                probe,
                intervention="cross_scale_rotation",
                rotation_fraction=0.25,
                shift_yx=(1, 1),
                boundary="reflect",
                transform="laplacian",
                crop_margin=16,
            )
        candidate_records[name] = {
            "bounded_period2_phase_peak": range_report[
                "bounded_period2_phase_peak"
            ],
            "translation_phase": translation,
            "identity_reconstruction_max_abs_error": result.report[
                "identity_reconstruction"
            ]["max_abs_error"],
            "range_composition_mode": range_report["mode"],
            "hard_clip_fraction": range_report["hard_clip_fraction"],
            "mechanism_ray_eligible": range_report["mechanism_ray_eligible"],
        }
    numeric = protocol["real_only_gates"]["numerics"]
    maximum_period2 = max(period2_values)
    maximum_translation = max(
        float(record["translation_phase"]["relative_l2_error"])
        for record in candidate_records.values()
    )
    return {
        "probe": specification,
        "expected_probe_sha256": EXPECTED_SYNTHETIC_PROBE_SHA256,
        "candidates": candidate_records,
        "maximum_bounded_period2_phase_peak": maximum_period2,
        "period2_maximum": numeric["maximum_synthetic_period2_phase_peak"],
        "maximum_translation_phase_relative_l2": maximum_translation,
        "translation_maximum": numeric["maximum_translation_phase_relative_l2"],
        "passed": bool(
            maximum_period2 < float(numeric["maximum_synthetic_period2_phase_peak"])
            and maximum_translation
            < float(numeric["maximum_translation_phase_relative_l2"])
        ),
    }


def ensure_variant_artifacts(
    metadata: pd.DataFrame,
    variant: VariantSpec,
    *,
    predictor: object,
    checkpoint_sha256: str,
    cache_root: Path,
    output: Path,
    stage: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: AccessLedger,
    access_kind: str = "real",
) -> tuple[pd.DataFrame, dict[str, object]]:
    if metadata.empty:
        raise ProtocolViolation(f"{stage} has no registered real images")
    records = metadata.to_dict("records")
    runtime_variant = variant_runtime_identity(variant)
    index_rows: list[dict[str, object] | None] = [None] * len(records)
    pending: list[tuple[int, dict[str, object], str, Path, bool]] = []
    reused = repaired = created = 0
    for index, row in enumerate(records):
        fingerprint = artifact_fingerprint(row, runtime_variant, checkpoint_sha256)
        cache_path = artifact_path(cache_root, fingerprint)
        if cache_path.exists():
            try:
                artifact = load_raw_artifact(cache_path, fingerprint)
                index_rows[index] = {
                    **row,
                    "variant": variant.name,
                    "artifact_fingerprint": fingerprint,
                    "artifact_path": str(cache_path),
                    "variant_report": artifact["variant_report"],
                }
                reused += 1
                continue
            except Exception:
                pending.append((index, row, fingerprint, cache_path, True))
        else:
            pending.append((index, row, fingerprint, cache_path, False))

    failures: list[dict[str, str]] = []
    csd = importlib.import_module("cyclo_pilot.csd")
    for chunk_start in range(0, len(pending), max(1, image_chunk_size)):
        chunk = pending[chunk_start : chunk_start + max(1, image_chunk_size)]
        decoded: list[tuple[np.ndarray, np.ndarray]] = []
        valid: list[tuple[int, dict[str, object], str, Path, bool, dict[str, object]]] = []
        for index, row, fingerprint, cache_path, was_repair in chunk:
            try:
                literal = str(row["path"])
                ledger.register(
                    literal,
                    operation="decode_image",
                    kind=access_kind,
                    purpose=f"{stage}:{variant.name}",
                )
                if variant.kind == "original":
                    decoded_item = decode_path(Path(literal), predictor, 256)
                    report = apply_variant(np.zeros((1, 1)), ORIGINAL)[1]
                else:
                    luma = csd.load_luma_center_crop(Path(literal), resolution=256)
                    transformed, report = apply_variant(luma, variant)
                    decoded_item = decode_luma(transformed, predictor, 256)
                decoded.append(decoded_item)
                valid.append((index, row, fingerprint, cache_path, was_repair, report))
            except Exception as error:
                failures.append({"path_sha256": sha256_text(str(row["path"])), "error": repr(error)})
        if decoded:
            try:
                artifacts = infer_raw_batch(decoded, predictor, inference_batch_size)
                for item, artifact in zip(valid, artifacts, strict=True):
                    index, row, fingerprint, cache_path, was_repair, report = item
                    write_raw_artifact(cache_path, fingerprint, artifact, report)
                    index_rows[index] = {
                        **row,
                        "variant": variant.name,
                        "artifact_fingerprint": fingerprint,
                        "artifact_path": str(cache_path),
                        "variant_report": report,
                    }
                    if was_repair:
                        repaired += 1
                    else:
                        created += 1
            except Exception as error:
                for _, row, *_ in valid:
                    failures.append({"path_sha256": sha256_text(str(row["path"])), "error": repr(error)})
        completed = reused + repaired + created + len(failures)
        print(
            f"  {stage}/{variant.name}: {min(completed, len(records))}/{len(records)} "
            f"created={created} reused={reused} repaired={repaired} failed={len(failures)}",
            flush=True,
        )
    if failures or any(row is None for row in index_rows):
        audit = {
            "stage": stage,
            "variant": runtime_variant,
            "expected": len(records),
            "created": created,
            "reused": reused,
            "repaired": repaired,
            "failed": len(failures),
            "failures": failures,
        }
        write_json(output / f"{stage}_{variant.name}_extraction_audit.json", audit)
        raise RuntimeError(f"{stage}/{variant.name}: {len(failures)} extraction failures")
    result = pd.DataFrame(index_rows)
    reports = result["variant_report"].tolist()
    identity_errors = [float(item["identity_reconstruction"]["max_abs_error"]) for item in reports]
    hard_clipping = [
        float(item.get("range_composition", {}).get("hard_clip_fraction", 0.0))
        for item in reports
    ]
    period2 = [
        float(
            item.get("range_composition", {})
            .get("bounded_period2_phase_peak", {})
            .get("maximum", 0.0)
        )
        for item in reports
    ]
    retentions = [
        item.get("range_composition", {}).get("bounded_norm_retention")
        for item in reports
    ]
    distortions = [
        item.get("range_composition", {}).get("relative_response_distortion")
        for item in reports
    ]
    eligible = [
        bool(item.get("range_composition", {}).get("mechanism_ray_eligible", True))
        for item in reports
    ]
    range_by_source: dict[str, object] = {}
    for source, group in result.groupby("source", sort=True):
        group_reports = group["variant_report"].tolist()
        source_retention = [
            item.get("range_composition", {}).get("bounded_norm_retention")
            for item in group_reports
        ]
        source_distortion = [
            item.get("range_composition", {}).get("relative_response_distortion")
            for item in group_reports
        ]
        source_retention = [float(value) for value in source_retention if value is not None]
        source_distortion = [float(value) for value in source_distortion if value is not None]
        range_by_source[str(source)] = {
            "median_bounded_norm_retention": (
                float(np.median(source_retention)) if source_retention else None
            ),
            "q95_relative_response_distortion": (
                higher_quantile(source_distortion, 0.95) if source_distortion else None
            ),
        }
    finite_retentions = [float(value) for value in retentions if value is not None]
    finite_distortions = [float(value) for value in distortions if value is not None]
    source_medians = [
        float(item["median_bounded_norm_retention"])
        for item in range_by_source.values()
        if item["median_bounded_norm_retention"] is not None
    ]
    source_q95 = [
        float(item["q95_relative_response_distortion"])
        for item in range_by_source.values()
        if item["q95_relative_response_distortion"] is not None
    ]
    audit = {
        "stage": stage,
        "variant": runtime_variant,
        "expected": len(records),
        "created": created,
        "reused": reused,
        "repaired": repaired,
        "failed": 0,
        "identity_reconstruction_max_abs_error": max(identity_errors, default=0.0),
        "maximum_hard_clipping_fraction": max(hard_clipping, default=0.0),
        "maximum_period2_phase_peak": max(period2, default=0.0),
        "all_mechanism_ray_eligible": all(eligible),
        "range_by_source": range_by_source,
        "source_balanced_median_response_norm_retention": (
            float(np.mean(source_medians)) if source_medians else None
        ),
        "source_balanced_q95_relative_response_distortion": (
            float(np.mean(source_q95)) if source_q95 else None
        ),
        "pooled_median_response_norm_retention_audit": (
            float(np.median(finite_retentions)) if finite_retentions else None
        ),
        "pooled_q95_relative_response_distortion_audit": (
            higher_quantile(finite_distortions, 0.95) if finite_distortions else None
        ),
    }
    write_json(output / f"{stage}_{variant.name}_extraction_audit.json", audit)
    return result, audit


def _artifact_from_index_row(row: Mapping[str, object]) -> dict[str, Any]:
    return load_raw_artifact(
        Path(str(row["artifact_path"])), str(row["artifact_fingerprint"])
    )


def load_map_batch(index: pd.DataFrame, key: str) -> np.ndarray:
    values = [np.asarray(_artifact_from_index_row(row)[key]) for row in index.to_dict("records")]
    if not values:
        raise ValueError("Cannot load an empty artifact batch")
    return np.stack(values)


def extract_feature_frame(
    index: pd.DataFrame,
    calibrator: object,
    *,
    crop: int = 0,
) -> pd.DataFrame:
    module = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    rows: list[dict[str, object]] = []
    for record in index.to_dict("records"):
        artifact = _artifact_from_index_row(record)
        q = np.asarray(artifact["q"], dtype=np.float64)
        scale = np.asarray(artifact["scale"], dtype=np.float64)
        z = calibrator.transform(q)
        corrected_scale = calibrator.scale[:, None, None] * scale
        if crop:
            if min(z.shape[-2:]) <= 2 * crop:
                raise ValueError("Feature crop removes the entire residual map")
            z = z[:, crop:-crop, crop:-crop]
            corrected_scale = corrected_scale[:, crop:-crop, crop:-crop]
        feature = module.extract_cimc_features(z, corrected_scale)
        row = {
            "path": record["path"],
            "source": record["source"],
            "role": record["role"],
            "variant": record["variant"],
            "content_sha256": record["content_sha256"],
        }
        row.update({name: float(value) for name, value in zip(module.FEATURE_NAMES, feature)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    numeric = frame[list(module.FEATURE_NAMES)].to_numpy(np.float64)
    if not np.all(np.isfinite(numeric)):
        raise RuntimeError("Invalid CIMC feature encountered; zero invalid-rate gate failed")
    return frame


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    names = importlib.import_module("cyclo_pilot.conditional_innovation_cone").FEATURE_NAMES
    return frame[list(names)].to_numpy(np.float64)


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> list[float]:
    if isinstance(successes, bool) or isinstance(total, bool):
        raise TypeError("successes and total must be integers")
    successes, total = int(successes), int(total)
    if total <= 0 or successes < 0 or successes > total:
        raise ValueError("Wilson interval requires 0 <= successes <= total and total > 0")
    z = float(norm.ppf(0.5 + confidence / 2.0))
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    radius = z / denominator * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def higher_quantile(values: Iterable[float], probability: float = 0.95) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError("Quantile values must be nonempty and finite")
    return float(np.quantile(array, probability, method="higher"))


def source_balanced_bootstrap(
    values: Sequence[float],
    source_labels: Sequence[str],
    sources: Sequence[str],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int,
) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    labels = np.asarray(source_labels, dtype=str)
    groups = {source: np.flatnonzero(labels == source) for source in sources}
    if not np.all(np.isfinite(array)) or any(len(indices) == 0 for indices in groups.values()):
        raise ValueError("Source-balanced bootstrap has invalid values or an empty source")
    source_means = {source: float(np.mean(array[index])) for source, index in groups.items()}
    point = float(np.mean(list(source_means.values())))
    generator = np.random.default_rng(seed)
    draws = np.empty(int(replicates), dtype=np.float64)
    for replicate in range(int(replicates)):
        draws[replicate] = np.mean(
            [
                np.mean(array[generator.choice(index, len(index), replace=True)])
                for index in groups.values()
            ]
        )
    interval = np.quantile(draws, (0.025, 0.975)).astype(float).tolist()
    return {
        "source_balanced_mean": point,
        "source_means": source_means,
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "ci95": interval,
    }


def fpr_summary(scores: pd.DataFrame, threshold: float) -> dict[str, object]:
    if not {"source", "score"}.issubset(scores):
        raise ValueError("FPR frame requires source and score")
    if scores.empty or not np.all(np.isfinite(scores["score"].to_numpy(np.float64))):
        raise ValueError("FPR scores must be nonempty and finite")
    by_source: dict[str, object] = {}
    source_rates: list[float] = []
    for source, group in scores.groupby("source", sort=True):
        decisions = group["score"].to_numpy(np.float64) > float(threshold)
        count = int(decisions.sum())
        total = int(len(decisions))
        rate = count / total
        source_rates.append(rate)
        by_source[str(source)] = {
            "false_positives": count,
            "total": total,
            "fpr": rate,
            "wilson_ci95": wilson_interval(count, total),
        }
    all_decisions = scores["score"].to_numpy(np.float64) > float(threshold)
    all_count = int(all_decisions.sum())
    return {
        "threshold": float(threshold),
        "comparison": ">",
        "source_balanced_fpr": float(np.mean(source_rates)),
        "pooled_false_positives": all_count,
        "pooled_total": int(len(all_decisions)),
        "pooled_fpr": float(np.mean(all_decisions)),
        "pooled_wilson_ci95": wilson_interval(all_count, len(all_decisions)),
        "by_source": by_source,
    }


def freeze_threshold(scores: pd.DataFrame, sources: Sequence[str] = SOURCES) -> tuple[float, dict[str, float]]:
    thresholds: dict[str, float] = {}
    for source in sources:
        selected = scores.loc[scores["source"].astype(str).eq(source), "score"]
        if selected.empty:
            raise ValueError(f"Threshold calibration is empty for {source}")
        thresholds[source] = higher_quantile(selected, 0.95)
    return max(thresholds.values()), thresholds


REAL_GATE_NAMES = (
    "predictor_affine_calibration",
    "numerics_locality",
    "candidate_ray_stability",
    "held_apart_intervention_sensitivity",
    "fixed_threshold",
    "untouched_real",
    "complete_post_predictor_calibration_loso",
    "benign_stress",
)


def aggregate_real_gates(gates: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    missing = set(REAL_GATE_NAMES) - set(gates)
    extra = set(gates) - set(REAL_GATE_NAMES)
    if missing or extra:
        raise ProtocolViolation(f"Real gate set changed; missing={sorted(missing)}, extra={sorted(extra)}")
    passed = all(item.get("passed") is True for item in gates.values())
    return {
        "gate_order": list(REAL_GATE_NAMES),
        "passed_count": int(sum(item.get("passed") is True for item in gates.values())),
        "required_count": len(REAL_GATE_NAMES),
        "passed": bool(passed),
    }


@dataclass
class OperatorState:
    calibrator: object
    geometry: object
    ray_matrix: np.ndarray
    ray_names: tuple[str, ...]
    rays: Mapping[str, object]
    admissions: Mapping[str, object]
    threshold: float | None = None
    source_thresholds: Mapping[str, float] | None = None
    registered_real_hashes: frozenset[str] = frozenset()


def _jsonable_dataclass(value: object) -> dict[str, object]:
    raw = asdict(value)

    def convert(item: object) -> object:
        if isinstance(item, np.ndarray):
            return item.astype(float).tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, dict):
            return {str(key): convert(val) for key, val in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(val) for val in item]
        return item

    return convert(raw)  # type: ignore[return-value]


def _subset(index: pd.DataFrame, sources: Sequence[str]) -> pd.DataFrame:
    selected = index.loc[index["source"].astype(str).isin(map(str, sources))].copy()
    if selected.empty:
        raise ValueError("Source subset is empty")
    return selected.reset_index(drop=True)


def fit_affine_calibrator(scale_fit_index: pd.DataFrame, sources: Sequence[str]) -> object:
    module = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    selected = _subset(scale_fit_index, sources)
    q = load_map_batch(selected, "q")
    try:
        return module.ResidualScaleCalibrator.fit(q, selected["source"].astype(str).tolist())
    finally:
        del q


def predictor_affine_gate(
    predictor_index: pd.DataFrame,
    calibrator: object,
    protocol: Mapping[str, Any],
) -> tuple[dict[str, object], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    all_positive = True
    for record in predictor_index.to_dict("records"):
        artifact = _artifact_from_index_row(record)
        target = np.asarray(artifact["target"], dtype=np.float64)
        mean = np.asarray(artifact["mu"], dtype=np.float64)
        scale = np.asarray(artifact["scale"], dtype=np.float64)
        unconditional_q = np.asarray(artifact["unconditional_q"], dtype=np.float64)
        target_scale = np.asarray(artifact["target_scale"], dtype=np.float64)[:, None, None]
        all_positive = all_positive and bool(np.all(np.isfinite(scale)) and np.all(scale > 0.0))
        nll_delta = calibrator.calibrated_minus_raw_nll(np.asarray(artifact["q"], dtype=np.float64))
        row: dict[str, object] = {
            "path": record["path"],
            "source": record["source"],
            "role": record["role"],
            "macro_calibrated_minus_raw_nll": float(np.mean(nll_delta)),
        }
        conditional_error = target - mean
        marginal_error = unconditional_q * target_scale
        for band, name in enumerate(SUBBANDS):
            row[f"conditional_mse_{name}"] = float(np.mean(conditional_error[band] ** 2))
            row[f"marginal_mse_{name}"] = float(np.mean(marginal_error[band] ** 2))
            row[f"calibrated_minus_raw_nll_{name}"] = float(np.mean(nll_delta[band]))
        rows.append(row)
    frame = pd.DataFrame(rows)
    cells: dict[str, object] = {}
    mse_pass = True
    for source in SOURCES:
        selected = frame.loc[frame["source"].astype(str).eq(source)]
        for name in SUBBANDS:
            conditional = float(selected[f"conditional_mse_{name}"].mean())
            marginal = float(selected[f"marginal_mse_{name}"].mean())
            passed = bool(np.isfinite(conditional) and np.isfinite(marginal) and conditional < marginal)
            cells[f"{source}|{name}"] = {
                "conditional_mse": conditional,
                "registered_marginal_mse": marginal,
                "relative_gain": float(1.0 - conditional / marginal) if marginal > 0 else None,
                "passed": passed,
            }
            mse_pass = mse_pass and passed
    bootstrap = source_balanced_bootstrap(
        frame["macro_calibrated_minus_raw_nll"].to_numpy(np.float64),
        frame["source"].astype(str).tolist(),
        SOURCES,
        replicates=BOOTSTRAP_REPLICATES,
        seed=int(protocol["seeds"]["bootstrap"]),
    )
    nll_pass = bool(float(bootstrap["ci95"][1]) < 0.0)
    result = {
        "conditional_mse_cells": cells,
        "all_45_source_band_cells_improve": mse_pass,
        "finite_positive_predicted_scales": all_positive,
        "calibrated_minus_raw_nll": bootstrap,
        "affine_center": np.asarray(calibrator.center, dtype=float).tolist(),
        "affine_scale": np.asarray(calibrator.scale, dtype=float).tolist(),
        "passed": bool(mse_pass and all_positive and nll_pass),
    }
    return result, frame


def _single_ray_scores(features: pd.DataFrame, geometry: object, direction: np.ndarray) -> np.ndarray:
    representation = geometry.transform(feature_matrix(features))
    coefficient = np.maximum(representation @ np.asarray(direction, dtype=np.float64), 0.0)
    return coefficient * coefficient


def score_feature_frame(
    features: pd.DataFrame,
    geometry: object,
    ray_matrix: np.ndarray,
) -> pd.DataFrame:
    module = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    representation = geometry.transform(feature_matrix(features))
    projection = module.nnls_cone_projection(representation, ray_matrix)
    frame = features[["path", "source", "role", "variant", "content_sha256"]].copy()
    frame["score"] = np.asarray(projection.score, dtype=np.float64)
    frame["nnls_coefficient_sum_audit"] = np.asarray(projection.coefficient_sum, dtype=np.float64)
    frame["nnls_maximum_coefficient_audit"] = np.asarray(
        projection.maximum_coefficient, dtype=np.float64
    )
    frame["cone_residual_norm_audit"] = np.asarray(projection.residual_norm, dtype=np.float64)
    if not np.all(np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy(np.float64))):
        raise RuntimeError("Nonfinite CIMC score or audit")
    return frame


def _candidate_stability_record(ray: object, gates: Mapping[str, Any]) -> dict[str, object]:
    return {
        "retained_norm_fraction": float(ray.retained_norm_fraction),
        "minimum_cross_source_cosine": float(ray.minimum_pairwise_source_cosine),
        "pairwise_source_cosines": dict(ray.pairwise_source_cosines),
        "squared_benign_nuisance_projection": float(ray.squared_benign_nuisance_projection),
        "retained_norm_passed": bool(
            ray.retained_norm_fraction >= float(gates["minimum_retained_norm"])
        ),
        "cross_source_cosine_passed": bool(
            ray.minimum_pairwise_source_cosine >= float(gates["minimum_cross_source_cosine"])
        ),
        "benign_projection_passed": bool(
            ray.squared_benign_nuisance_projection
            <= float(gates["maximum_squared_benign_nuisance_projection"])
        ),
    }


def fit_operator_state(
    indices: Mapping[str, pd.DataFrame],
    *,
    fit_sources: Sequence[str],
    protocol: Mapping[str, Any],
) -> tuple[OperatorState, dict[str, object], dict[str, pd.DataFrame]]:
    module = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    sources = tuple(map(str, fit_sources))
    calibrator = fit_affine_calibrator(_subset(indices["scale_original"], sources), sources)

    feature_keys = (
        "reference_original", "reference_jpeg95", "reference_resize0875",
        "direction_original", "direction_fine_fit", "direction_rotation_fit",
        "direction_excess_fit", "intervention_original", "intervention_fine_gate",
        "intervention_rotation_gate",
    )
    features = {
        key: extract_feature_frame(_subset(indices[key], sources), calibrator)
        for key in feature_keys
    }
    reference_sources = features["reference_original"]["source"].astype(str).tolist()
    geometry = module.ReferenceGeometry.fit(
        feature_matrix(features["reference_original"]),
        reference_sources,
        benign_variants={
            "jpeg95": feature_matrix(features["reference_jpeg95"]),
            "resize0875": feature_matrix(features["reference_resize0875"]),
        },
    )
    direction_sources = features["direction_original"]["source"].astype(str).tolist()
    candidate_fit_features = {
        "fine_detail_loss": features["direction_fine_fit"],
        "cross_scale_rotation": features["direction_rotation_fit"],
    }
    rays: dict[str, object] = {}
    ray_fit_errors: dict[str, str] = {}
    for name, intervened in candidate_fit_features.items():
        try:
            rays[name] = module.fit_source_balanced_ray(
                feature_matrix(features["direction_original"]),
                feature_matrix(intervened),
                direction_sources,
                geometry,
            )
        except Exception as error:
            # A failed candidate is excluded by the declared real-only rule;
            # it does not suppress an independently valid candidate.
            ray_fit_errors[name] = repr(error)
    if not rays:
        raise RuntimeError(f"No candidate ray could be fit: {ray_fit_errors}")
    try:
        excess_ray = module.fit_source_balanced_ray(
            feature_matrix(features["direction_original"]),
            feature_matrix(features["direction_excess_fit"]),
            direction_sources,
            geometry,
        )
        fine_excess_audit: dict[str, object] = {
            "defined": True,
            "direction_cosine": (
                module.direction_cosine(
                    rays["fine_detail_loss"].direction, excess_ray.direction
                )
                if "fine_detail_loss" in rays
                else None
            ),
        }
    except Exception as error:
        # Fine excess is a sign sanity report only.  An undefined/degenerate
        # excess direction must never reject an otherwise valid mechanism.
        fine_excess_audit = {
            "defined": False,
            "direction_cosine": None,
            "error": repr(error),
        }
    gate_sources = features["intervention_original"]["source"].astype(str).to_numpy()
    intervention_variants = {
        "fine_detail_loss": features["intervention_fine_gate"],
        "cross_scale_rotation": features["intervention_rotation_gate"],
    }
    sensitivity: dict[str, object] = {}
    admissions: dict[str, object] = {}
    candidate_pairs: dict[str, tuple[object, object]] = {}
    ray_gates = protocol["real_only_gates"]["ray"]
    intervention_gates = protocol["real_only_gates"]["intervention"]
    for name, ray in rays.items():
        original_score = _single_ray_scores(features["intervention_original"], geometry, ray.direction)
        variant_score = _single_ray_scores(intervention_variants[name], geometry, ray.direction)
        labels = np.concatenate((np.zeros(len(original_score)), np.ones(len(variant_score))))
        auc = float(roc_auc_score(labels, np.concatenate((original_score, variant_score))))
        differences = variant_score - original_score
        by_source = {
            source: float(np.median(differences[gate_sources == source])) for source in sources
        }
        admission = module.evaluate_candidate_admission(
            name,
            ray,
            intervention_auroc=auc,
            per_source_paired_median_score_change=by_source,
            minimum_retained_norm=float(ray_gates["minimum_retained_norm"]),
            minimum_cross_source_cosine=float(ray_gates["minimum_cross_source_cosine"]),
            maximum_squared_benign_projection=float(
                ray_gates["maximum_squared_benign_nuisance_projection"]
            ),
            minimum_intervention_auroc=float(
                intervention_gates["minimum_auroc_each_admitted_ray"]
            ),
        )
        admissions[name] = admission
        candidate_pairs[name] = (ray, admission)
        sensitivity[name] = {
            "intervention_auroc": auc,
            "per_source_paired_median_score_change": by_source,
            "admitted": bool(admission.admitted),
            "exclusion_reasons": list(admission.reasons),
        }
    for name, error in ray_fit_errors.items():
        sensitivity[name] = {
            "intervention_auroc": None,
            "per_source_paired_median_score_change": {},
            "admitted": False,
            "exclusion_reasons": ["candidate_ray_fit_failed"],
            "fit_error": error,
        }
    ray_matrix, ray_names = module.admitted_ray_matrix(candidate_pairs)
    ray_set = module.evaluate_ray_set_admission(
        ray_matrix,
        maximum_gram_condition=float(ray_gates["two_ray_maximum_gram_condition"]),
        minimum_effective_rank=float(ray_gates["two_ray_minimum_effective_rank"]),
    )
    state = OperatorState(
        calibrator=calibrator,
        geometry=geometry,
        ray_matrix=ray_matrix,
        ray_names=ray_names,
        rays=rays,
        admissions=admissions,
    )
    stability = {name: _candidate_stability_record(ray, ray_gates) for name, ray in rays.items()}
    for name, error in ray_fit_errors.items():
        stability[name] = {
            "retained_norm_fraction": None,
            "minimum_cross_source_cosine": None,
            "pairwise_source_cosines": {},
            "squared_benign_nuisance_projection": None,
            "retained_norm_passed": False,
            "cross_source_cosine_passed": False,
            "benign_projection_passed": False,
            "fit_error": error,
        }
    stability_eligible = {
        name: bool(
            item["retained_norm_passed"]
            and item["cross_source_cosine_passed"]
            and item["benign_projection_passed"]
        )
        for name, item in stability.items()
    }
    audit = {
        "affine_calibration": {
            "source_order": list(calibrator.source_order),
            "center": np.asarray(calibrator.center).tolist(),
            "scale": np.asarray(calibrator.scale).tolist(),
        },
        "geometry": {
            "source_order": list(geometry.source_order),
            "source_nuisance_rank": geometry.source_nuisance_rank,
            "benign_nuisance_rank": geometry.benign_nuisance_rank,
            "combined_nuisance_rank": geometry.nuisance_rank,
            "within_source_covariance_eigenvalue_min": float(
                np.min(geometry.within_source_eigenvalues)
            ),
        },
        "candidate_stability": stability,
        "stability_eligible": stability_eligible,
        "fine_loss_vs_excess_direction_report_only": fine_excess_audit,
        "intervention_sensitivity": sensitivity,
        "admitted_ray_names": list(ray_names),
        "ray_set": _jsonable_dataclass(ray_set),
    }
    return state, audit, features


@dataclass(frozen=True)
class CompleteRefitBuild:
    """One controlled D0 LOSO build plus non-serialized fit evidence."""

    fold: object
    diagnostics: Mapping[str, object]
    operator_state: object


def build_complete_refit_fold(
    indices: Mapping[str, pd.DataFrame],
    *,
    heldout_source: str,
    fit_sources: Sequence[str],
    protocol: Mapping[str, Any],
    fit_operator_fn: Callable[..., tuple[object, Mapping[str, object], object]] | None = None,
    extract_feature_fn: Callable[..., pd.DataFrame] | None = None,
    score_feature_fn: Callable[..., pd.DataFrame] | None = None,
) -> CompleteRefitBuild:
    """Build one 5-to-4 LOSO fold from physically source-filtered inputs.

    The source partition happens here, before any fitted dependency receives
    an index.  Consequently even an accidentally source-insensitive callback
    cannot inspect held-out fit-role rows.  Dependency injection exists only
    for image-free poison tests; production uses the registered functions.
    """

    heldout = str(heldout_source)
    sources = tuple(map(str, fit_sources))
    if heldout not in SOURCES:
        raise ProtocolViolation(f"Unknown D0 LOSO held-out source: {heldout}")
    expected_fit = set(SOURCES) - {heldout}
    if len(sources) != len(expected_fit) or set(sources) != expected_fit:
        raise ProtocolViolation(
            f"D0 LOSO {heldout} requires exactly the other four registered sources"
        )
    required_keys = {
        "scale_original",
        "reference_original",
        "reference_jpeg95",
        "reference_resize0875",
        "direction_original",
        "direction_fine_fit",
        "direction_rotation_fit",
        "direction_excess_fit",
        "intervention_original",
        "intervention_fine_gate",
        "intervention_rotation_gate",
        "threshold_original",
        "heldout_original",
    }
    missing = required_keys - set(indices)
    if missing:
        raise ProtocolViolation(f"D0 LOSO indices are incomplete: {sorted(missing)}")
    fit_indices: dict[str, pd.DataFrame] = {}
    fit_row_counts: dict[str, int] = {}
    fit_index_sources: dict[str, list[str]] = {}
    for key, frame in indices.items():
        if "source" not in frame:
            raise ProtocolViolation(f"D0 LOSO index lacks source column: {key}")
        selected = frame.loc[frame["source"].astype(str).isin(sources)].copy()
        selected = selected.reset_index(drop=True)
        observed_sources = sorted(selected["source"].astype(str).unique().tolist())
        if key in required_keys and set(observed_sources) != set(sources):
            raise ProtocolViolation(
                f"D0 LOSO fit index {key} does not cover all four fit sources"
            )
        if selected["source"].astype(str).eq(heldout).any():
            raise AssertionError(f"Held-out source leaked into sanitized fit index: {key}")
        fit_indices[str(key)] = selected
        fit_row_counts[str(key)] = int(len(selected))
        fit_index_sources[str(key)] = observed_sources
    heldout_index = indices["heldout_original"].loc[
        indices["heldout_original"]["source"].astype(str).eq(heldout)
    ].copy().reset_index(drop=True)
    if heldout_index.empty or set(heldout_index["source"].astype(str)) != {heldout}:
        raise ProtocolViolation(f"D0 LOSO held-out evaluation index is empty: {heldout}")

    fit_operator = fit_operator_state if fit_operator_fn is None else fit_operator_fn
    extract_features = extract_feature_frame if extract_feature_fn is None else extract_feature_fn
    score_features = score_feature_frame if score_feature_fn is None else score_feature_fn
    fold_state, fold_audit, _ = fit_operator(
        fit_indices,
        fit_sources=sources,
        protocol=protocol,
    )
    ray_set = fold_audit.get("ray_set")
    if not isinstance(ray_set, Mapping) or ray_set.get("admitted") is not True:
        raise RuntimeError(f"LOSO {heldout}: admitted ray set failed")
    calibration_features = extract_features(
        fit_indices["threshold_original"], fold_state.calibrator
    )
    calibration_scores = score_features(
        calibration_features, fold_state.geometry, fold_state.ray_matrix
    )
    if not {"source", "score"}.issubset(calibration_scores):
        raise ProtocolViolation("D0 LOSO calibration scorer lacks source/score")
    if set(calibration_scores["source"].astype(str)) != set(sources):
        raise ProtocolViolation("D0 LOSO calibration scores are not four-source isolated")
    heldout_features = extract_features(heldout_index, fold_state.calibrator)
    heldout_scores = score_features(
        heldout_features, fold_state.geometry, fold_state.ray_matrix
    )
    if not {"source", "score"}.issubset(heldout_scores):
        raise ProtocolViolation("D0 LOSO held-out scorer lacks source/score")
    if set(heldout_scores["source"].astype(str)) != {heldout}:
        raise ProtocolViolation("D0 LOSO held-out scores contain a fit source")
    threshold, source_thresholds = freeze_threshold(calibration_scores, sources)
    core = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    fold = core.CompleteRefitFold(
        heldout_source=heldout,
        fit_sources=sources,
        calibration_scores_by_source={
            source: calibration_scores.loc[
                calibration_scores["source"].astype(str).eq(source), "score"
            ].to_numpy(np.float64)
            for source in sources
        },
        heldout_scores=heldout_scores["score"].to_numpy(np.float64),
        refit_components=core.REQUIRED_LOSO_REFIT_COMPONENTS,
    )
    component_fit_sources = {
        component: list(sources)
        for component in sorted(core.REQUIRED_LOSO_REFIT_COMPONENTS)
    }
    diagnostics = {
        "heldout_source": heldout,
        "fit_sources": list(sources),
        "source_partition_applied_before_fit": True,
        "heldout_source_absent_from_every_fit_index": True,
        "fit_index_sources": fit_index_sources,
        "fit_row_counts": fit_row_counts,
        "component_fit_sources": component_fit_sources,
        "threshold": float(threshold),
        "source_thresholds": source_thresholds,
        "operator": fold_audit,
    }
    return CompleteRefitBuild(
        fold=fold,
        diagnostics=diagnostics,
        operator_state=fold_state,
    )


def _failed_gate(reason: str) -> dict[str, object]:
    return {"passed": False, "not_run_or_failed_reason": str(reason)}


def _remaining_failed_gates(completed: Mapping[str, Mapping[str, object]], reason: str) -> dict[str, object]:
    gates: dict[str, Mapping[str, object]] = dict(completed)
    for name in REAL_GATE_NAMES:
        gates.setdefault(name, _failed_gate(reason))
    return {"gates": gates, "aggregate": aggregate_real_gates(gates)}


def save_operator_state(path: Path, state: OperatorState) -> None:
    geometry = state.geometry
    metadata = {
        "ray_names": list(state.ray_names),
        "threshold": state.threshold,
        "source_thresholds": state.source_thresholds,
        "calibrator_source_order": list(state.calibrator.source_order),
        "geometry_source_order": list(geometry.source_order),
        "benign_direction_names": list(geometry.benign_direction_names),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
        calibrator_center=np.asarray(state.calibrator.center),
        calibrator_scale=np.asarray(state.calibrator.scale),
        geometry_coordinate_center=np.asarray(geometry.coordinate_center),
        geometry_coordinate_scale=np.asarray(geometry.coordinate_scale),
        geometry_coordinate_clip=np.asarray(
            [geometry.clip_low, geometry.clip_high], dtype=np.float64
        ),
        geometry_whitener=np.asarray(geometry.whitener),
        geometry_pooled_whitened_center=np.asarray(
            geometry.pooled_whitened_center
        ),
        geometry_nuisance_basis=np.asarray(geometry.nuisance_basis),
        ray_matrix=np.asarray(state.ray_matrix),
    )


def maybe_load_genimage_manifest(
    manifest_literal: str | None,
    *,
    real_gate_passed: bool,
    unlock_genimage: bool,
    ledger: AccessLedger,
) -> pd.DataFrame | None:
    """Hard-deny deferred metadata in this real-only executable.

    The arguments remain only so older callers fail closed without touching a
    supplied path.  A separately named and hash-locked downstream executor is
    required after all real-only gates pass.
    """

    raise ProtocolViolation(
        "GenImage metadata are disabled in the CIMC-D0 real-only runner"
    )


def environment_audit() -> dict[str, object]:
    import scipy
    import sklearn
    import torch

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
    }


def write_report(
    path: Path,
    metrics: Mapping[str, object],
    downstream: Mapping[str, object] | None = None,
) -> None:
    aggregate = metrics.get("aggregate", {})
    lines = [
        "# CIMC-D0-v1.1 report",
        "",
        f"Real-only gates: **{'PASS' if aggregate.get('passed') else 'FAIL'}** "
        f"({aggregate.get('passed_count', 0)}/{aggregate.get('required_count', 8)}).",
        "",
        "This real-only runner cannot access GenImage, fake, or Chameleon metadata.",
        "",
        "## Real-only gates",
        "",
    ]
    gates = metrics.get("gates", {})
    for index, name in enumerate(REAL_GATE_NAMES, 1):
        value = gates.get(name, {}) if isinstance(gates, Mapping) else {}
        lines.append(f"{index}. `{name}`: **{'PASS' if value.get('passed') else 'FAIL'}**")
    heldout = gates.get("untouched_real", {}) if isinstance(gates, Mapping) else {}
    if isinstance(heldout, Mapping) and "fpr" in heldout:
        lines.extend(["", "## Fixed-threshold real FPR", ""])
        fpr = heldout["fpr"]
        lines.append(
            f"Source-balanced FPR: `{float(fpr['source_balanced_fpr']):.6f}`; "
            f"pooled Wilson 95% CI: `{fpr['pooled_wilson_ci95']}`."
        )
        for source, item in fpr["by_source"].items():
            lines.append(
                f"- {source}: FPR `{float(item['fpr']):.6f}`, "
                f"Wilson 95% CI `{item['wilson_ci95']}`"
            )
    lines.extend(["", "## Deferred evaluation", ""])
    if downstream is None:
        lines.append(
            "GenImage was not accessed; a separately registered downstream executor is required."
        )
    else:
        lines.append("GenImage was accessed only after all real-only gates passed and explicit unlock.")
        if "metrics" in downstream:
            lines.append(f"GenImage metrics: `{json.dumps(downstream['metrics'], sort_keys=True)}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run locked CIMC-D0-v1.1")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-chunk-size", type=int, default=4)
    parser.add_argument("--inference-batch-size", type=int, default=18)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    # Full orchestration is defined below the public helpers so tests can prove
    # the access boundary without touching images.  A locked protocol is a hard
    # prerequisite; every unlocked or hash-drifted protocol is refused.
    args = parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    clear_stale_public_results(output)
    ledger = AccessLedger()
    try:
        protocol_path = Path(args.protocol)
        protocol = read_locked_protocol(protocol_path, ledger)
        result = run_real_only_pipeline(
            protocol,
            protocol_path=protocol_path,
            output=output,
            cache_root=Path(args.cache),
            device=str(args.device),
            image_chunk_size=int(args.image_chunk_size),
            inference_batch_size=int(args.inference_batch_size),
            ledger=ledger,
        )
        runtime_state = result.pop("_runtime_state", None)
        write_json(output / "real_only_metrics.json", result)
        downstream = None
        final = {"real_only": result, "downstream": downstream}
        write_json(output / "metrics.json", final)
        write_report(output / "report.md", result, downstream)
        if not result["aggregate"]["passed"]:
            raise RealGateFailure("CIMC real-only gates failed; downstream access was forbidden")
    finally:
        write_json(output / "access_ledger.json", ledger.to_dict())


def run_real_only_pipeline(
    protocol: Mapping[str, Any],
    *,
    protocol_path: Path,
    output: Path,
    cache_root: Path,
    device: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: AccessLedger,
) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    implementation_audit = verify_implementation_parents(protocol, ledger, PROJECT_ROOT)
    synthetic_audit = synthetic_numeric_audit(protocol)
    parent_audit = verify_real_parents(protocol, ledger, PROJECT_ROOT)
    revised, manifest_audit = load_and_verify_revised_manifest(
        parent_audit["real_manifest_path"], ledger
    )
    public_manifest = revised.drop(columns=[], errors="ignore")
    public_manifest.to_csv(output / "real_manifest.csv", index=False)
    manifest_audit["output_manifest_sha256"] = sha256_file(output / "real_manifest.csv")
    write_json(output / "manifest_audit.json", manifest_audit)

    checkpoint = Path(parent_audit["predictor_path"])
    predictor = load_predictor(checkpoint, device)
    indices: dict[str, pd.DataFrame] = {}
    extraction_audits: dict[str, object] = {}

    def extract(key: str, role: str, variant: VariantSpec) -> pd.DataFrame:
        metadata = revised.loc[revised["role"].eq(role)].reset_index(drop=True)
        index, audit = ensure_variant_artifacts(
            metadata,
            variant,
            predictor=predictor,
            checkpoint_sha256=parent_audit["predictor_sha256"],
            cache_root=cache_root,
            output=output,
            stage=key,
            image_chunk_size=image_chunk_size,
            inference_batch_size=inference_batch_size,
            ledger=ledger,
        )
        indices[key] = index
        extraction_audits[f"{key}|{variant.name}"] = audit
        return index

    # Gate 1 uses only its independent real roles.  A failure stops expensive
    # intervention extraction while still emitting an eight-gate FAIL record.
    extract("scale_original", "scale_fit", ORIGINAL)
    extract("predictor_original", "predictor_gate", ORIGINAL)
    calibrator = fit_affine_calibrator(indices["scale_original"], SOURCES)
    predictor_gate, predictor_rows = predictor_affine_gate(
        indices["predictor_original"], calibrator, protocol
    )
    predictor_rows.to_csv(output / "predictor_affine_gate.csv", index=False)
    gates: dict[str, Mapping[str, object]] = {
        "predictor_affine_calibration": predictor_gate
    }
    base: dict[str, object] = {
        "protocol_path": str(protocol_path),
        "protocol_sha256": sha256_file(protocol_path),
        "parents": parent_audit,
        "implementation": implementation_audit,
        "synthetic_numeric_audit": synthetic_audit,
        "manifest_audit": manifest_audit,
        "environment": environment_audit(),
        "extraction": extraction_audits,
    }
    if not predictor_gate["passed"]:
        stopped = _remaining_failed_gates(
            gates, "predictor/affine calibration gate failed; later real stages not run"
        )
        return {**base, **stopped}

    # Remaining original and paired real-only variants.
    extract("reference_original", "reference_fit", ORIGINAL)
    extract("reference_jpeg95", "reference_fit", JPEG95)
    extract("reference_resize0875", "reference_fit", RESIZE0875)
    extract("direction_original", "direction_fit", ORIGINAL)
    extract("direction_fine_fit", "direction_fit", FINE_LOSS_FIT)
    extract("direction_rotation_fit", "direction_fit", ROTATION_FIT)
    extract("direction_excess_fit", "direction_fit", FINE_EXCESS_FIT)
    extract("intervention_original", "intervention_gate", ORIGINAL)
    extract("intervention_fine_gate", "intervention_gate", FINE_LOSS_GATE)
    extract("intervention_rotation_gate", "intervention_gate", ROTATION_GATE)
    extract("threshold_original", "threshold_calibration", ORIGINAL)
    extract("heldout_original", "heldout_real_gate", ORIGINAL)
    extract("heldout_jpeg95", "heldout_real_gate", JPEG95)
    extract("heldout_resize0875", "heldout_real_gate", RESIZE0875)
    extract("heldout_jpeg75", "heldout_real_gate", JPEG75)

    try:
        state, operator_audit, _ = fit_operator_state(
            indices, fit_sources=SOURCES, protocol=protocol
        )
    except Exception as error:
        gates["numerics_locality"] = _failed_gate(
            f"operator could not be fit without invalid features: {error!r}"
        )
        stopped = _remaining_failed_gates(gates, "operator fit failed")
        base["extraction"] = extraction_audits
        return {**base, "operator_fit_error": repr(error), **stopped}

    ray_gate_config = protocol["real_only_gates"]["ray"]
    stability = operator_audit["candidate_stability"]
    at_least_one_stable = any(operator_audit["stability_eligible"].values())
    ray_set_pass = bool(operator_audit["ray_set"]["admitted"])
    gates["candidate_ray_stability"] = {
        "candidates": stability,
        "at_least_one_stability_eligible": at_least_one_stable,
        "fine_loss_vs_excess_direction_report_only": operator_audit[
            "fine_loss_vs_excess_direction_report_only"
        ],
        "final_admitted_ray_names": list(state.ray_names),
        "ray_set": operator_audit["ray_set"],
        "thresholds": dict(ray_gate_config),
        "passed": bool(at_least_one_stable and ray_set_pass),
    }
    sensitivity = operator_audit["intervention_sensitivity"]
    gates["held_apart_intervention_sensitivity"] = {
        "candidates": sensitivity,
        "minimum_admitted_rays": 1,
        "admitted_ray_names": list(state.ray_names),
        "passed": bool(len(state.ray_names) >= 1 and ray_set_pass),
    }

    threshold_features = extract_feature_frame(indices["threshold_original"], state.calibrator)
    threshold_scores = score_feature_frame(
        threshold_features, state.geometry, state.ray_matrix
    )
    threshold, source_thresholds = freeze_threshold(threshold_scores, SOURCES)
    state.threshold = threshold
    state.source_thresholds = source_thresholds
    state.registered_real_hashes = frozenset(
        revised["content_sha256"].astype(str).str.casefold().tolist()
    )
    threshold_scores.to_csv(output / "threshold_calibration_scores.csv", index=False)
    gates["fixed_threshold"] = {
        "source_quantile": 0.95,
        "quantile_method": "higher",
        "source_thresholds": source_thresholds,
        "fixed_threshold": threshold,
        "rule": "maximum of five source 95th percentiles",
        "passed": bool(set(source_thresholds) == set(SOURCES) and np.isfinite(threshold)),
    }

    heldout_features = extract_feature_frame(indices["heldout_original"], state.calibrator)
    heldout_scores = score_feature_frame(heldout_features, state.geometry, state.ray_matrix)
    heldout_scores.to_csv(output / "heldout_real_scores.csv", index=False)
    heldout_fpr = fpr_summary(heldout_scores, threshold)
    heldout_config = protocol["real_only_gates"]["heldout"]
    heldout_pass = bool(
        heldout_fpr["source_balanced_fpr"]
        <= float(heldout_config["maximum_source_balanced_overall_fpr"])
        and all(
            item["fpr"] <= float(heldout_config["maximum_each_source_fpr"])
            for item in heldout_fpr["by_source"].values()
        )
    )
    gates["untouched_real"] = {
        "fpr": heldout_fpr,
        "overall_maximum": heldout_config["maximum_source_balanced_overall_fpr"],
        "each_source_maximum": heldout_config["maximum_each_source_fpr"],
        "wilson_intervals_reported": True,
        "passed": heldout_pass,
    }

    # Locality compares the identical threshold images under an 8-pixel valid
    # center crop of already-computed maps; it never re-decodes images.
    crop_features = extract_feature_frame(
        indices["threshold_original"], state.calibrator, crop=8
    )
    crop_scores = score_feature_frame(crop_features, state.geometry, state.ray_matrix)
    crop_spearman = float(spearmanr(threshold_scores["score"], crop_scores["score"]).statistic)
    mechanism_audit_keys = (
        "direction_fine_fit|fine_loss_fit035",
        "direction_rotation_fit|cross_scale_rotation_fit025",
        "direction_excess_fit|fine_excess_fit035",
        "intervention_fine_gate|fine_loss_gate020",
        "intervention_rotation_gate|cross_scale_rotation_gate0125",
    )
    mechanism_audits = [extraction_audits[key] for key in mechanism_audit_keys]
    identity_max = max(float(item["identity_reconstruction_max_abs_error"]) for item in mechanism_audits)
    hard_clipping_max = max(float(item["maximum_hard_clipping_fraction"]) for item in mechanism_audits)
    real_period2_max = max(
        float(item["maximum_period2_phase_peak"]) for item in mechanism_audits
    )
    synthetic_period2_max = float(
        synthetic_audit["maximum_bounded_period2_phase_peak"]
    )
    translation_max = float(
        synthetic_audit["maximum_translation_phase_relative_l2"]
    )
    numeric_config = protocol["real_only_gates"]["numerics"]
    candidate_audits = {
        "fine_detail_loss": [
            extraction_audits["direction_fine_fit|fine_loss_fit035"],
            extraction_audits["intervention_fine_gate|fine_loss_gate020"],
        ],
        "cross_scale_rotation": [
            extraction_audits["direction_rotation_fit|cross_scale_rotation_fit025"],
            extraction_audits[
                "intervention_rotation_gate|cross_scale_rotation_gate0125"
            ],
        ],
    }
    response_audit: dict[str, object] = {}
    response_pass = True
    for name, audits in candidate_audits.items():
        # Each registered fit/gate strength must independently retain the
        # signal; averaging a destructive strength with an easy one is banned.
        strength_records = []
        for item in audits:
            retention = item["source_balanced_median_response_norm_retention"]
            distortion = item["source_balanced_q95_relative_response_distortion"]
            passed = bool(
                item["all_mechanism_ray_eligible"]
                and retention is not None
                and float(retention)
                >= float(
                    numeric_config[
                        "minimum_source_balanced_median_response_norm_retention"
                    ]
                )
                and distortion is not None
                and float(distortion)
                <= float(
                    numeric_config[
                        "maximum_source_balanced_q95_relative_response_distortion"
                    ]
                )
            )
            strength_records.append(
                {
                    "variant": item["variant"],
                    "source_balanced_median_response_norm_retention": retention,
                    "source_balanced_q95_relative_response_distortion": distortion,
                    "range_by_source": item["range_by_source"],
                    "passed": passed,
                }
            )
            response_pass = response_pass and passed
        response_audit[name] = strength_records
    gates["numerics_locality"] = {
        "identity_reconstruction_max_abs_error": identity_max,
        "identity_maximum": numeric_config["identity_reconstruction_max_error"],
        "invalid_feature_rate": 0.0,
        "invalid_feature_rate_required": numeric_config["invalid_feature_rate"],
        "maximum_hard_clipping_fraction": hard_clipping_max,
        "hard_clipping_maximum": numeric_config["maximum_hard_clipping_fraction"],
        "synthetic_phase_audit": synthetic_audit,
        "maximum_synthetic_period2_phase_peak": synthetic_period2_max,
        "synthetic_period2_maximum": numeric_config[
            "maximum_synthetic_period2_phase_peak"
        ],
        "maximum_real_image_period2_phase_peak_report_only": real_period2_max,
        "real_image_period2_phase_peak_role": "report only",
        "maximum_translation_phase_relative_l2": translation_max,
        "translation_phase_maximum": numeric_config[
            "maximum_translation_phase_relative_l2"
        ],
        "mechanism_response_audit": response_audit,
        "minimum_source_balanced_median_response_norm_retention": numeric_config[
            "minimum_source_balanced_median_response_norm_retention"
        ],
        "maximum_source_balanced_q95_relative_response_distortion": numeric_config[
            "maximum_source_balanced_q95_relative_response_distortion"
        ],
        "valid_center_crop_pixels_each_side": 8,
        "original_vs_crop_score_spearman": crop_spearman,
        "minimum_crop_spearman": numeric_config["minimum_valid_crop_score_spearman"],
        "checkerboard_audit_performed": True,
        "passed": bool(
            identity_max <= float(numeric_config["identity_reconstruction_max_error"])
            and hard_clipping_max <= float(numeric_config["maximum_hard_clipping_fraction"])
            and synthetic_period2_max
            < float(numeric_config["maximum_synthetic_period2_phase_peak"])
            and translation_max < float(
                numeric_config["maximum_translation_phase_relative_l2"]
            )
            and response_pass
            and np.isfinite(crop_spearman)
            and crop_spearman >= float(numeric_config["minimum_valid_crop_score_spearman"])
        ),
    }

    # Complete LOSO refits affine calibration, features, geometry, nuisance
    # span, mechanism rays and threshold.  No full-fit object is reused.
    core = importlib.import_module("cyclo_pilot.conditional_innovation_cone")
    loso_diagnostics: dict[str, object] = {}

    def refit_fold(heldout_source: str, fit_sources: tuple[str, ...]) -> object:
        built = build_complete_refit_fold(
            indices,
            heldout_source=heldout_source,
            fit_sources=fit_sources,
            protocol=protocol,
        )
        loso_diagnostics[heldout_source] = built.diagnostics
        return built.fold

    try:
        loso = core.complete_refit_loso(SOURCES, refit_fold, quantile=0.95)
        loso_max = float(
            protocol["real_only_gates"]["full_refit_post_predictor_calibration_loso"][
                "maximum_each_heldout_source_fpr"
            ]
        )
        loso_pass = bool(len(loso) == len(SOURCES) and all(item["fpr"] <= loso_max for item in loso.values()))
        gates["complete_post_predictor_calibration_loso"] = {
            "folds": loso,
            "fold_diagnostics": loso_diagnostics,
            "maximum_each_heldout_source_fpr": loso_max,
            "completed_fold_count": len(loso),
            "passed": loso_pass,
        }
    except Exception as error:
        gates["complete_post_predictor_calibration_loso"] = {
            "fold_diagnostics": loso_diagnostics,
            "error": repr(error),
            "completed_fold_count": len(loso_diagnostics),
            "passed": False,
        }

    stress_results: dict[str, object] = {}
    for name, index in (
        ("jpeg95", indices["heldout_jpeg95"]),
        ("resize0875", indices["heldout_resize0875"]),
        ("jpeg75_report_only", indices["heldout_jpeg75"]),
    ):
        features = extract_feature_frame(index, state.calibrator)
        scores = score_feature_frame(features, state.geometry, state.ray_matrix)
        scores.to_csv(output / f"heldout_{name}_scores.csv", index=False)
        stress_results[name] = fpr_summary(scores, threshold)
    stress_gate = protocol["real_only_gates"]["benign_stress"]
    stress_pass = bool(
        stress_results["jpeg95"]["source_balanced_fpr"]
        <= float(stress_gate["maximum_jpeg95_fpr"])
        and stress_results["resize0875"]["source_balanced_fpr"]
        <= float(stress_gate["maximum_resize0875_fpr"])
    )
    gates["benign_stress"] = {
        "jpeg95": stress_results["jpeg95"],
        "resize0875": stress_results["resize0875"],
        "jpeg75_report_only": stress_results["jpeg75_report_only"],
        "maximum_jpeg95_fpr": stress_gate["maximum_jpeg95_fpr"],
        "maximum_resize0875_fpr": stress_gate["maximum_resize0875_fpr"],
        "passed": stress_pass,
    }

    aggregate = aggregate_real_gates(gates)
    save_operator_state(output / "operator_state.npz", state)
    operator_definition_sha = sha256_file(output / "operator_state.npz")
    base["extraction"] = extraction_audits
    result = {
        **base,
        "operator_audit": operator_audit,
        "operator_state_sha256": operator_definition_sha,
        "gates": gates,
        "aggregate": aggregate,
        "_runtime_state": state,
    }
    return result


def run_deferred_genimage(
    manifest_literal: str | None,
    *,
    real_result: Mapping[str, object],
    unlock_genimage: bool,
    protocol: Mapping[str, Any],
    output: Path,
    cache_root: Path,
    device: str,
    image_chunk_size: int,
    inference_batch_size: int,
    ledger: AccessLedger,
    operator_state: OperatorState | None = None,
) -> dict[str, object] | None:
    raise ProtocolViolation(
        "GenImage evaluation is not implemented in this real-only runner; "
        "use a separately registered downstream executor after all gates pass"
    )
    manifest = maybe_load_genimage_manifest(
        manifest_literal,
        real_gate_passed=bool(real_result.get("aggregate", {}).get("passed", False)),
        unlock_genimage=unlock_genimage,
        ledger=ledger,
    )
    if manifest is None:
        return None
    if operator_state is None or operator_state.threshold is None:
        raise ProtocolViolation("Authorized GenImage evaluation lacks a frozen real-only operator")
    required = {"path", "label", "generator"}
    missing = required - set(manifest)
    if missing:
        raise ProtocolViolation(f"GenImage manifest lacks columns: {sorted(missing)}")
    metadata = manifest.copy()
    metadata["path"] = metadata["path"].astype(str)
    metadata["label"] = metadata["label"].astype(str).str.strip().str.casefold()
    metadata["generator"] = metadata["generator"].astype(str).str.strip()
    if set(metadata["label"].unique()) != {"real", "fake"}:
        raise ProtocolViolation("GenImage labels must contain exactly real and fake")
    lowered_paths = metadata["path"].str.replace("\\", "/", regex=False).str.casefold()
    if lowered_paths.str.contains("/chameleon/", regex=False).any():
        raise ProtocolViolation("Chameleon content cannot enter GenImage development")
    if lowered_paths.str.contains("dda-coco", regex=False).any():
        raise ProtocolViolation("DDA-COCO is disabled")
    if metadata["path"].map(canonical_path).duplicated().any():
        raise ProtocolViolation("GenImage manifest repeats a normalized path")
    observed_hashes: list[str] = []
    for literal in metadata["path"]:
        observed_hashes.append(
            ledger_sha256_file(
                literal, ledger, kind="genimage", purpose="verify deferred GenImage content"
            )
        )
    if "content_sha256" in metadata:
        claimed = metadata["content_sha256"].astype(str).str.strip().str.casefold()
        if not claimed.eq(pd.Series(observed_hashes, index=metadata.index)).all():
            raise ProtocolViolation("GenImage manifest contains a stale content SHA256")
    metadata["content_sha256"] = observed_hashes
    if metadata["content_sha256"].duplicated().any():
        raise ProtocolViolation("GenImage manifest contains byte-identical rows")
    overlap = set(metadata["content_sha256"]) & set(operator_state.registered_real_hashes)
    if overlap:
        raise ProtocolViolation(f"GenImage overlaps registered real-only content ({len(overlap)})")
    metadata["source"] = np.where(
        metadata["label"].eq("real"),
        "genimage_real",
        "fake::" + metadata["generator"].astype(str),
    )
    metadata["role"] = "genimage_development"
    metadata["phash64"] = "0000000000000000"
    metadata["selection_order"] = np.arange(len(metadata))
    predictor_path = PROJECT_ROOT / str(protocol["parents"]["predictor"])
    predictor = load_predictor(predictor_path, device)
    index, extraction = ensure_variant_artifacts(
        metadata,
        ORIGINAL,
        predictor=predictor,
        checkpoint_sha256=str(protocol["parents"]["predictor_sha256"]),
        cache_root=cache_root,
        output=output,
        stage="genimage_development",
        image_chunk_size=image_chunk_size,
        inference_batch_size=inference_batch_size,
        ledger=ledger,
        access_kind="genimage",
    )
    features = extract_feature_frame(index, operator_state.calibrator)
    scores = score_feature_frame(features, operator_state.geometry, operator_state.ray_matrix)
    scores["label"] = metadata["label"].to_numpy()
    scores["generator"] = metadata["generator"].to_numpy()
    scores.to_csv(output / "genimage_scores.csv", index=False)
    binary = scores["label"].eq("fake").astype(int).to_numpy()
    values = scores["score"].to_numpy(np.float64)
    decision = values > float(operator_state.threshold)
    real_mask = binary == 0
    fake_mask = binary == 1
    per_generator: dict[str, float] = {}
    real = scores.loc[scores["label"].eq("real")]
    for generator, fake in scores.loc[scores["label"].eq("fake")].groupby(
        "generator", sort=True
    ):
        pair = pd.concat((real, fake), ignore_index=True)
        pair_binary = pair["label"].eq("fake").astype(int)
        per_generator[str(generator)] = float(roc_auc_score(pair_binary, pair["score"]))
    metrics = {
        "overall_auroc": float(roc_auc_score(binary, values)),
        "macro_auroc": float(np.mean(list(per_generator.values()))),
        "minimum_generator_auroc": float(min(per_generator.values())),
        "per_generator_auroc": per_generator,
        "fixed_threshold": float(operator_state.threshold),
        "fixed_threshold_real_fpr": float(np.mean(decision[real_mask])),
        "fixed_threshold_fake_tpr": float(np.mean(decision[fake_mask])),
        "real_count": int(real_mask.sum()),
        "fake_count": int(fake_mask.sum()),
    }
    result = {
        "manifest_literal_sha256": sha256_text(str(manifest_literal)),
        "manifest_sha256": sha256_file(str(manifest_literal)),
        "extraction": extraction,
        "metrics": metrics,
        "access_boundary": "opened only after all eight real gates PASS and explicit unlock",
    }
    write_json(output / "genimage_metrics.json", result)
    return result


if __name__ == "__main__":
    main()
