"""Execute the locked PATCH-MIL P0 v0.1 ResNet50 development protocol.

The default invocation is a metadata/lock preflight only.  Image I/O, model
construction, and model forward require the explicit
``--execute-locked-protocol`` flag.  Chameleon is denied before any filesystem
operation on a matching path.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

# This must precede the first CUDA context or cuBLAS matmul.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, __version__ as PILLOW_VERSION
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = ROOT / "PATCH_MIL_P0_PROTOCOL.json"
DEFAULT_LOCK = ROOT / "PATCH_MIL_P0_LOCK.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "patch_mil_p0" / "run_v0_1"
SEED = 2026073104
GENERATORS = ("adm", "glide", "midjourney", "sdv5", "vqdm", "wukong")
GROUP_IDS = tuple(f"g{i}_{generator}" for i, generator in enumerate(GENERATORS))
TOP_K = 20
EXPECTED_MANIFEST_SHA256 = (
    "fa6d57f71be566736cccfaf313ac943eff1e07e120976be15bbaa79d7d419d35"
)
EXPECTED_WEIGHT_SHA256 = (
    "773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb"
)
EXPECTED_WEIGHT_PATH = Path(
    "C:/Users/czh/.cache/huggingface/hub/"
    "models--timm--resnet50.a1_in1k/snapshots/"
    "767268603ca0cb0bfe326fa87277f19c419566ef/model.safetensors"
)
EXPECTED_ENVIRONMENT = {
    "python": "3.13.2",
    "numpy": "2.2.4",
    "torch": "2.7.0+cu126",
    "timm": "1.0.21",
    "Pillow": "11.2.1",
    "scikit_learn": "1.6.1",
    "cuda_runtime": "12.6",
    "cudnn": 90701,
    "cublas_workspace_config": ":4096:8",
}


class ProtocolViolation(RuntimeError):
    """A lock, registered artifact, frozen value, or access rule changed."""


class ExecutionNotAuthorized(RuntimeError):
    """Image/model execution was attempted without the explicit CLI grant."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_self_sha256(payload: Mapping[str, Any], field_path: Sequence[str]) -> str:
    normalized = json.loads(json.dumps(payload, allow_nan=False))
    cursor: dict[str, Any] = normalized
    for key in field_path[:-1]:
        value = cursor.get(key)
        if not isinstance(value, dict):
            raise ProtocolViolation(f"missing self-hash parent: {'.'.join(field_path)}")
        cursor = value
    leaf = field_path[-1]
    if leaf not in cursor:
        raise ProtocolViolation(f"missing self-hash field: {'.'.join(field_path)}")
    cursor[leaf] = None
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return sha256_bytes(canonical.encode("utf-8"))


def hard_deny_chameleon(value: str | Path, purpose: str) -> None:
    if "chameleon" in str(value).casefold():
        raise ProtocolViolation(
            f"Chameleon hard deny before filesystem access ({purpose}): {value}"
        )


def selection_hash(path: str) -> str:
    return sha256_bytes(f"{SEED}|{path}".encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    hard_deny_chameleon(path, "JSON path")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_equal(actual: Any, expected: Any, name: str) -> None:
    if actual != expected:
        raise ProtocolViolation(f"frozen value changed: {name}: {actual!r} != {expected!r}")


def validate_protocol_semantics(protocol: Mapping[str, Any]) -> None:
    _require_equal(protocol.get("name"), "PATCH-MIL-P0-v0.1-ResNet50", "name")
    _require_equal(protocol.get("version"), "0.1", "version")
    _require_equal(protocol.get("locked"), True, "locked")
    _require_equal(protocol.get("seed"), SEED, "seed")
    track = protocol["scientific_track"]
    _require_equal(track["type"], "supervised_performance", "track type")
    _require_equal(track["is_real_only"], False, "Real-Only boundary")
    _require_equal(track["is_confirmation"], False, "confirmation boundary")
    deny = protocol["hard_denials"]
    _require_equal(deny["path_substrings_casefold"], ["chameleon"], "hard deny")

    manifest = protocol["manifest"]
    _require_equal(manifest["path"], "outputs/patch_mil_p0/manifest.csv", "manifest path")
    _require_equal(manifest["sha256"], EXPECTED_MANIFEST_SHA256, "manifest hash")
    _require_equal(manifest["rows"], 240, "manifest rows")
    _require_equal(manifest["generator_order"], list(GENERATORS), "generator order")

    backbone = protocol["backbone"]
    _require_equal(backbone["model"], "timm/resnet50.a1_in1k", "backbone")
    _require_equal(backbone["timm_create_model_name"], "resnet50.a1_in1k", "timm name")
    _require_equal(backbone["features_only"], False, "features_only")
    _require_equal(backbone["layer3_capture"], "forward_hook", "layer3 capture")
    _require_equal(backbone["classifier_logits"], 1000, "semantic logits")
    _require_equal(backbone["reduction"], 16, "reduction")
    _require_equal(backbone["feature_shape_chw"], [1024, 14, 14], "feature shape")
    _require_equal(backbone["patch_count"], 196, "patch count")
    _require_equal(backbone["feature_dimension"], 1024, "feature dimension")
    _require_equal(backbone["frozen"], True, "frozen backbone")
    _require_equal(backbone["dinov2_active"], False, "DINO status")
    _require_equal(backbone["weight_sha256"], EXPECTED_WEIGHT_SHA256, "weight hash")
    _require_equal(
        backbone["weight_path"], EXPECTED_WEIGHT_PATH.as_posix(), "weight path"
    )

    pipeline = protocol["input_pipeline"]
    _require_equal(pipeline["square_center_crop"], True, "square crop")
    _require_equal(pipeline["resize"], [259, 259], "resize")
    _require_equal(pipeline["center_crop_xyxy"], [17, 17, 241, 241], "center crop")
    _require_equal(pipeline["jpeg"], {
        "quality": 75,
        "subsampling": 2,
        "optimize": False,
        "progressive": False,
        "roundtrips": 1,
    }, "JPEG")

    head = protocol["head"]
    _require_equal(
        head["aggregator"],
        "boundary_tie_averaged_topk_patch_logits_mean",
        "aggregator",
    )
    _require_equal(head["top_fraction"], 0.1, "top fraction")
    _require_equal(head["top_k"], TOP_K, "top k")
    training = protocol["training"]
    _require_equal(training["folds"], 6, "folds")
    _require_equal(training["steps"], 300, "steps")
    _require_equal(training["learning_rate"], 0.01, "learning rate")
    _require_equal(training["l2_w"], 0.001, "L2")
    _require_equal(training["group_reducer"], "torch.stack(group_losses).max()", "hard max")
    _require_equal(training["initial_hardmax_spread_at_most"], 1e-12, "tie spread")
    _require_equal(training["initial_hardmax_tie_gradient"], 0.2, "hard-max tie gradient")
    _require_equal(training["initial_bias_gradient_abs_at_most"], 1e-12, "bias audit")

    stats = protocol["statistics"]
    _require_equal(stats["bootstrap_replicates"], 2000, "bootstrap count")
    _require_equal(stats["permutation_replicates"], 20, "permutation count")
    _require_equal(stats["permutation_fail_fast"], True, "permutation fail-fast")
    controls = protocol["metadata_shortcut_audit"]
    _require_equal(
        controls["extended_codec_negative_control"]["dimension"], 41,
        "codec-control dimension",
    )
    _require_equal(
        controls["extended_codec_negative_control"]["head_access"], False,
        "codec-control isolation",
    )
    _require_equal(
        controls["semantic_negative_control"]["head_access"], False,
        "semantic-control isolation",
    )
    _require_equal(protocol["gap_localization_control"]["top_k_equivalent"], 196, "GAP")
    gates = protocol["go_no_go"]
    _require_equal(gates["patch_macro_minus_p3_at_least"], 0.02, "P3 gain gate")
    _require_equal(gates["patch_macro_minus_gap_at_least"], 0.02, "GAP gain gate")
    _require_equal(
        gates["metadata_logistic_two_sided_logo_macro_auc_at_most"], 0.6,
        "base7 gate",
    )
    _require_equal(
        gates["codec_logistic_two_sided_logo_macro_auc_at_most"], 0.6,
        "codec macro gate",
    )
    _require_equal(
        gates["semantic_logistic_two_sided_logo_macro_auc_at_most"], 0.6,
        "semantic macro gate",
    )
    _require_equal(protocol["execution"]["batch_size"], 16, "batch size")
    _require_equal(protocol["execution"]["device"], "cuda:0", "device")
    _require_equal(
        protocol["execution"]["output_directory"],
        "outputs/patch_mil_p0/run_v0_1",
        "output directory",
    )


def validate_manifest_rows(rows: list[dict[str, str]]) -> None:
    required = {
        "manifest_row_id", "fold_id", "group_id", "path", "source", "role",
        "label", "generator", "paired_generator", "content_id",
        "selection_sha256", "S_P3",
    }
    if len(rows) != 240:
        raise ProtocolViolation(f"manifest must contain 240 rows, found {len(rows)}")
    if set(rows[0]) != required:
        raise ProtocolViolation(f"manifest columns changed: {sorted(set(rows[0]) ^ required)}")
    paths = [row["path"] for row in rows]
    for path in paths:
        hard_deny_chameleon(path, "manifest image path")
    if len({path.casefold() for path in paths}) != 240:
        raise ProtocolViolation("manifest paths are not unique under case-folding")
    content_ids = [row["content_id"] for row in rows]
    if len({content_id.casefold() for content_id in content_ids}) != 240:
        raise ProtocolViolation("manifest content_id values are not unique under case-folding")
    if [int(row["manifest_row_id"]) for row in rows] != list(range(240)):
        raise ProtocolViolation("manifest_row_id sequence changed")
    if Counter(row["label"] for row in rows) != {"real": 120, "fake": 120}:
        raise ProtocolViolation("manifest label counts changed")
    if {row["source"] for row in rows} != {"genimage"}:
        raise ProtocolViolation("manifest source must be exactly genimage")
    if {row["role"] for row in rows} != {"development_test"}:
        raise ProtocolViolation("manifest role must be exactly development_test")
    real_rows = [row for row in rows if row["label"] == "real"]
    if any(
        not Path(row["path"]).name.casefold().startswith("ilsvrc2012_val_")
        or Path(row["path"]).suffix.casefold() != ".jpeg"
        for row in real_rows
    ):
        raise ProtocolViolation("real provenance must be ILSVRC2012_val_*.JPEG")
    if any(row["selection_sha256"] != selection_hash(row["path"]) for row in rows):
        raise ProtocolViolation("manifest path-selection hash mismatch")
    if any(not math.isfinite(float(row["S_P3"])) for row in rows):
        raise ProtocolViolation("manifest contains non-finite P3")
    for index, (group_id, generator) in enumerate(zip(GROUP_IDS, GENERATORS)):
        group = [row for row in rows if row["group_id"] == group_id]
        if len(group) != 40:
            raise ProtocolViolation(f"{group_id} must contain 40 rows")
        expected_fold = f"fold{index}_holdout_{generator}"
        if any(row["fold_id"] != expected_fold for row in group):
            raise ProtocolViolation(f"fold id changed for {group_id}")
        if any(row["paired_generator"] != generator for row in group):
            raise ProtocolViolation(f"paired generator changed for {group_id}")
        real = [row for row in group if row["label"] == "real"]
        fake = [row for row in group if row["label"] == "fake"]
        if len(real) != 20 or len(fake) != 20:
            raise ProtocolViolation(f"{group_id} must contain 20 real and 20 fake")
        if any(row["generator"] != "real" for row in real):
            raise ProtocolViolation(f"real generator marker changed for {group_id}")
        if any(row["generator"] != generator for row in fake):
            raise ProtocolViolation(f"fake generator mismatch for {group_id}")
        expected_slice = rows[index * 40 : (index + 1) * 40]
        if expected_slice != group:
            raise ProtocolViolation(f"manifest group order changed for {group_id}")


def load_manifest_without_image_access(path: Path) -> list[dict[str, str]]:
    hard_deny_chameleon(path, "manifest CSV path")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    validate_manifest_rows(rows)
    return rows


def manifest_provenance_audit(rows: list[dict[str, str]]) -> dict[str, Any]:
    extensions: dict[str, dict[str, int]] = {}
    directory_markers: dict[str, dict[str, int]] = {}
    for label in ("real", "fake"):
        selected = [row for row in rows if row["label"] == label]
        extensions[label] = dict(sorted(Counter(
            Path(row["path"]).suffix.casefold() for row in selected
        ).items()))
        directory_markers[label] = dict(sorted(Counter(
            "nature" if "\\nature\\" in row["path"].casefold()
            else "ai" if "\\ai\\" in row["path"].casefold()
            else "other"
            for row in selected
        ).items()))
    perfect_extension = extensions == {"real": {".jpeg": 120}, "fake": {".png": 120}}
    perfect_directory = directory_markers == {
        "real": {"nature": 120}, "fake": {"ai": 120}
    }
    return {
        "extension_counts_by_label": extensions,
        "directory_marker_counts_by_label": directory_markers,
        "extension_perfectly_predicts_label": perfect_extension,
        "directory_marker_perfectly_predicts_label": perfect_directory,
        "path_or_extension_allowed_as_model_input": False,
        "interpretation": "known provenance confound; codec controls are blocking negative controls",
        "real_split": "120/120 basenames match ILSVRC2012_val_*.JPEG",
        "pretraining_familiarity_risk": (
            "ResNet50 public weights are documented as ImageNet-train pretrained; "
            "standard train/val split implies no claimed exact overlap, but the local "
            "weight alone cannot prove training membership. The 1000-logit control "
            "tests class/domain familiarity but cannot prove absence of overlap."
        ),
    }


def validate_environment() -> dict[str, Any]:
    import timm

    observed = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "timm": timm.__version__,
        "Pillow": PILLOW_VERSION,
        "scikit_learn": SKLEARN_VERSION,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    expected = EXPECTED_ENVIRONMENT
    if observed != expected:
        raise ProtocolViolation(f"runtime dependency drift: {observed!r} != {expected!r}")
    if not torch.cuda.is_available():
        raise ProtocolViolation("locked cuda:0 device is unavailable")
    return observed


def verify_auxiliary_artifacts(
    implementation: Mapping[str, Any],
    lock_files: Mapping[str, str],
    root: Path,
) -> tuple[dict[str, Path], dict[str, str]]:
    auxiliary_spec = {
        "manifest_builder": (
            implementation["manifest_builder_path"],
            implementation["manifest_builder_sha256"],
        ),
        "documentation": (
            implementation["documentation_path"],
            implementation["documentation_sha256"],
        ),
        "manifest_audit": (
            implementation["manifest_audit_path"],
            implementation["manifest_audit_sha256"],
        ),
        "tests": (
            implementation["test_path"],
            implementation["test_sha256"],
        ),
    }
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for name, (relative_path, registered_hash) in auxiliary_spec.items():
        path = root / relative_path
        hard_deny_chameleon(path, f"registered auxiliary artifact {name}")
        observed_hash = sha256_file(path)
        _require_equal(observed_hash, registered_hash, f"protocol {name} hash")
        _require_equal(observed_hash, lock_files[name], f"lock {name} hash")
        paths[name] = path
        hashes[name] = observed_hash
    return paths, hashes


@dataclass
class PreflightContext:
    protocol: dict[str, Any]
    lock: dict[str, Any]
    manifest_rows: list[dict[str, str]]
    manifest_path: Path
    weight_path: Path
    environment: dict[str, Any]
    protocol_path: Path
    lock_path: Path
    runner_path: Path
    auxiliary_paths: dict[str, Path]
    auxiliary_hashes: dict[str, str]
    protocol_file_sha256: str
    lock_file_sha256: str
    protocol_canonical_sha256: str


def verify_preflight(
    protocol_path: Path = DEFAULT_PROTOCOL,
    lock_path: Path = DEFAULT_LOCK,
    *,
    runner_path: Path | None = None,
) -> PreflightContext:
    runner_path = Path(__file__) if runner_path is None else runner_path
    for value, purpose in (
        (protocol_path, "protocol"), (lock_path, "external lock"),
        (runner_path, "runner implementation"),
    ):
        hard_deny_chameleon(value, purpose)

    lock = read_json(lock_path)
    lock_file_hash = sha256_file(lock_path)
    _require_equal(lock.get("name"), "PATCH-MIL-P0-v0.1-lock", "lock name")
    _require_equal(lock.get("locked"), True, "lock status")
    registered_lock_hash = lock.get("canonical_sha256_excluding_self")
    observed_lock_hash = canonical_self_sha256(lock, ("canonical_sha256_excluding_self",))
    _require_equal(observed_lock_hash, registered_lock_hash, "external lock self hash")

    protocol_file_hash = sha256_file(protocol_path)
    _require_equal(protocol_file_hash, lock["files"]["protocol_json"], "protocol byte hash")
    protocol = read_json(protocol_path)
    validate_protocol_semantics(protocol)
    protocol_canonical_hash = canonical_self_sha256(
        protocol, ("implementation", "protocol_canonical_sha256_excluding_self")
    )
    _require_equal(
        protocol_canonical_hash,
        protocol["implementation"]["protocol_canonical_sha256_excluding_self"],
        "protocol canonical self hash",
    )
    _require_equal(protocol_canonical_hash, lock["protocol_canonical_sha256"], "lock protocol canonical hash")

    manifest_path = ROOT / protocol["manifest"]["path"]
    weight_path = Path(protocol["backbone"]["weight_path"])
    hard_deny_chameleon(manifest_path, "registered manifest")
    hard_deny_chameleon(weight_path, "registered weight")
    manifest_hash = sha256_file(manifest_path)
    weight_hash = sha256_file(weight_path)
    runner_hash = sha256_file(runner_path)
    _require_equal(manifest_hash, EXPECTED_MANIFEST_SHA256, "manifest byte hash")
    _require_equal(manifest_hash, lock["files"]["manifest"], "lock manifest hash")
    _require_equal(weight_hash, EXPECTED_WEIGHT_SHA256, "weight byte hash")
    _require_equal(weight_hash, lock["files"]["weight"], "lock weight hash")
    _require_equal(runner_hash, protocol["implementation"]["runner_sha256"], "runner hash")
    _require_equal(runner_hash, lock["files"]["runner"], "lock runner hash")

    auxiliary_paths, auxiliary_hashes = verify_auxiliary_artifacts(
        protocol["implementation"], lock["files"], ROOT
    )

    rows = load_manifest_without_image_access(manifest_path)
    environment = validate_environment()
    return PreflightContext(
        protocol=dict(protocol), lock=dict(lock), manifest_rows=rows,
        manifest_path=manifest_path, weight_path=weight_path,
        environment=environment, protocol_file_sha256=protocol_file_hash,
        protocol_path=protocol_path, lock_path=lock_path, runner_path=runner_path,
        auxiliary_paths=auxiliary_paths, auxiliary_hashes=auxiliary_hashes,
        lock_file_sha256=lock_file_hash,
        protocol_canonical_sha256=protocol_canonical_hash,
    )


@dataclass
class AccessLedger:
    authorized: bool
    image_paths_opened: list[str] = field(default_factory=list)
    image_files_hashed: int = 0
    image_files_decoded: int = 0
    model_constructed: int = 0
    model_forward_calls: int = 0
    images_forwarded: int = 0

    def image_open(self, path: str) -> None:
        hard_deny_chameleon(path, "image open")
        if not self.authorized:
            raise ExecutionNotAuthorized("image open denied before explicit execution grant")
        self.image_paths_opened.append(path)

    def model_construct(self) -> None:
        if not self.authorized:
            raise ExecutionNotAuthorized("model construction denied before explicit execution grant")
        self.model_constructed += 1

    def model_forward(self, batch_size: int) -> None:
        if not self.authorized:
            raise ExecutionNotAuthorized("model forward denied before explicit execution grant")
        self.model_forward_calls += 1
        self.images_forwarded += int(batch_size)


def boundary_tie_averaged_topk_mean(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Exact top-k mean with a permutation-equivariant cutoff-tie subgradient.

    Forward values equal the ordinary top-k mean.  If the k-th largest value is
    tied, the residual top-k mass is distributed uniformly over every value on
    that boundary.  In particular, all-zero logits give every patch gradient
    1/N instead of selecting arbitrary row-major locations.
    """
    if logits.ndim != 2:
        raise ValueError("logits must have shape [image, patch]")
    if not 0 < top_k <= logits.shape[1]:
        raise ValueError("invalid top_k")
    detached = logits.detach()
    top_values = torch.topk(detached, k=top_k, dim=1, largest=True, sorted=True).values
    tau = top_values[:, -1:]
    above = detached > tau
    tied = detached == tau
    above_count = above.sum(dim=1, keepdim=True)
    tied_count = tied.sum(dim=1, keepdim=True)
    residual = top_k - above_count
    weights = above.to(logits.dtype) / float(top_k)
    weights = weights + tied.to(logits.dtype) * (
        residual.to(logits.dtype) / (float(top_k) * tied_count.to(logits.dtype))
    )
    surrogate = (weights * logits).sum(dim=1)
    exact = top_values.mean(dim=1)
    return exact.detach() + (surrogate - surrogate.detach())


def stable_topk_mean(features: torch.Tensor, w: torch.Tensor, b: torch.Tensor, top_k: int) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError("features must have shape [image, patch, channel]")
    if not 0 < top_k <= features.shape[1]:
        raise ValueError("invalid top_k")
    logits = torch.einsum("npc,c->np", features, w) + b
    return boundary_tie_averaged_topk_mean(logits, top_k)


def group_rank_losses(
    scores: torch.Tensor,
    labels: np.ndarray,
    group_ids: np.ndarray,
    train_groups: Sequence[str],
) -> torch.Tensor:
    losses = []
    for group_id in train_groups:
        fake_idx = np.flatnonzero((group_ids == group_id) & (labels == 1))
        real_idx = np.flatnonzero((group_ids == group_id) & (labels == 0))
        if len(fake_idx) != 20 or len(real_idx) != 20:
            raise ProtocolViolation(f"training group {group_id} lost its 20/20 balance")
        fake = scores[torch.as_tensor(fake_idx, device=scores.device)]
        real = scores[torch.as_tensor(real_idx, device=scores.device)]
        losses.append(F.softplus(-(fake[:, None] - real[None, :])).mean())
    return torch.stack(losses)


@dataclass
class HeadFit:
    w: np.ndarray
    b: float
    initial_audit: dict[str, Any]
    final_group_losses: dict[str, float]


def audit_constant_bias_cancellation() -> float:
    """Numerically probe the exact cancellation of a shared score bias.

    This float64 probe is deliberately independent of the optimizer graph; the
    production head has no bias Parameter at all.
    """
    bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
    fake = torch.linspace(-1.0, 1.0, 20, dtype=torch.float64) + bias
    real = torch.linspace(0.75, -0.75, 20, dtype=torch.float64) + bias
    loss = F.softplus(-(fake[:, None] - real[None, :])).mean()
    loss.backward()
    return 0.0 if bias.grad is None else float(abs(bias.grad.item()))


def fit_head(
    features: torch.Tensor,
    labels: np.ndarray,
    group_ids: np.ndarray,
    train_groups: Sequence[str],
    *,
    top_k: int = TOP_K,
    steps: int = 300,
    learning_rate: float = 0.01,
    l2_w: float = 0.001,
) -> HeadFit:
    if steps < 1:
        raise ValueError("steps must be positive")
    w = torch.nn.Parameter(torch.zeros(features.shape[2], device=features.device, dtype=torch.float32))
    # The public score formula contains b, but paired ranking cannot identify a
    # common bias.  It is an audited constant zero and is not optimizer state.
    optimizer = torch.optim.Adam([w], lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)

    zero_bias = torch.zeros((), device=features.device, dtype=torch.float32)
    scores = stable_topk_mean(features, w, zero_bias, top_k)
    group_losses = group_rank_losses(scores, labels, group_ids, train_groups)
    group_losses.retain_grad()
    values = group_losses.detach().cpu().double().numpy()
    spread = float(values.max() - values.min())
    log2_error = float(np.max(np.abs(values - math.log(2.0))))
    if spread > 1e-12 or log2_error > 1e-7:
        raise ProtocolViolation(
            f"initial hard-max tie audit failed: spread={spread}, "
            f"log2_error={log2_error}"
        )
    loss = group_losses.max() + l2_w * w.square().sum()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if group_losses.grad is None:
        raise ProtocolViolation("hard-max group-loss gradients were not retained")
    hardmax_gradients = group_losses.grad.detach().cpu().double().numpy()
    expected_hardmax_gradients = np.full(len(train_groups), 1.0 / len(train_groups))
    if not np.allclose(hardmax_gradients, expected_hardmax_gradients, rtol=0.0, atol=1e-7):
        raise ProtocolViolation(
            f"scalar torch.max did not split an exact tie uniformly: {hardmax_gradients}"
        )
    bias_gradient = audit_constant_bias_cancellation()
    if bias_gradient > 1e-12:
        raise ProtocolViolation(f"bias did not cancel from paired loss: |grad_b|={bias_gradient}")
    optimizer.step()
    initial_audit = {
        "train_group_order": list(train_groups),
        "group_losses": {group: float(value) for group, value in zip(train_groups, values)},
        "spread": spread,
        "log2_max_abs_error": log2_error,
        "hardmax_tie_gradients": {
            group: float(value)
            for group, value in zip(train_groups, hardmax_gradients)
        },
        "bias_gradient_abs": bias_gradient,
    }

    for _ in range(1, steps):
        zero_bias = torch.zeros((), device=features.device, dtype=torch.float32)
        scores = stable_topk_mean(features, w, zero_bias, top_k)
        group_losses = group_rank_losses(scores, labels, group_ids, train_groups)
        loss = group_losses.max() + l2_w * w.square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        zero_bias = torch.zeros((), device=features.device, dtype=torch.float32)
        scores = stable_topk_mean(features, w, zero_bias, top_k)
        final = group_rank_losses(scores, labels, group_ids, train_groups)
    return HeadFit(
        w=w.detach().cpu().numpy().astype(np.float32),
        b=0.0,
        initial_audit=initial_audit,
        final_group_losses={group: float(value) for group, value in zip(train_groups, final.cpu().tolist())},
    )


def score_with_head(features: torch.Tensor, fit: HeadFit, top_k: int = TOP_K) -> np.ndarray:
    w = torch.as_tensor(fit.w, device=features.device, dtype=torch.float32)
    b = torch.as_tensor(fit.b, device=features.device, dtype=torch.float32)
    with torch.no_grad():
        scores = stable_topk_mean(features, w, b, top_k)
    return scores.detach().cpu().double().numpy()


def fit_logo_fold(
    features: torch.Tensor,
    assigned_labels: np.ndarray,
    group_ids: np.ndarray,
    heldout: str,
    *,
    steps: int = 300,
    top_k: int = TOP_K,
) -> tuple[np.ndarray, HeadFit, np.ndarray]:
    if heldout not in GROUP_IDS:
        raise ValueError(f"unknown heldout group: {heldout}")
    train_groups = tuple(group for group in GROUP_IDS if group != heldout)
    train_idx = np.flatnonzero(group_ids != heldout)
    heldout_idx = np.flatnonzero(group_ids == heldout)
    fit = fit_head(
        features[train_idx], assigned_labels[train_idx], group_ids[train_idx],
        train_groups, top_k=top_k, steps=steps, learning_rate=0.01, l2_w=0.001,
    )
    scores = score_with_head(features[heldout_idx], fit, top_k)
    return scores, fit, heldout_idx


def train_logo(
    features: torch.Tensor,
    true_labels: np.ndarray,
    assigned_labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    steps: int = 300,
    top_k: int = TOP_K,
) -> tuple[np.ndarray, list[HeadFit]]:
    output = np.full(len(true_labels), np.nan, dtype=np.float64)
    fits: list[HeadFit] = []
    for heldout in GROUP_IDS:
        scores, fit, heldout_idx = fit_logo_fold(
            features, assigned_labels, group_ids, heldout, steps=steps, top_k=top_k
        )
        output[heldout_idx] = scores
        fits.append(fit)
    if not np.isfinite(output).all():
        raise ProtocolViolation("not every row received exactly one finite OOF score")
    return output, fits


def group_aucs(scores: np.ndarray, true_labels: np.ndarray, group_ids: np.ndarray) -> dict[str, float]:
    output: dict[str, float] = {}
    for group_id, generator in zip(GROUP_IDS, GENERATORS):
        mask = group_ids == group_id
        output[generator] = float(roc_auc_score(true_labels[mask], scores[mask]))
    return output


def macro_auc(scores: np.ndarray, true_labels: np.ndarray, group_ids: np.ndarray) -> float:
    return float(np.mean(list(group_aucs(scores, true_labels, group_ids).values())))


def two_sided_aucs(raw_by_group: Mapping[str, float]) -> dict[str, float]:
    return {
        str(key): max(float(value), 1.0 - float(value))
        for key, value in raw_by_group.items()
    }


def prior_gates_allow_permutation(gates: Mapping[str, bool]) -> bool:
    if not gates:
        raise ValueError("pre-permutation gate mapping must not be empty")
    return all(value is True for value in gates.values())


def paired_bootstrap_delta(
    patch_scores: np.ndarray,
    p3_scores: np.ndarray,
    true_labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    replicates: int = 2000,
    seed: int = SEED,
) -> tuple[np.ndarray, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    deltas = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        patch_aucs = []
        p3_aucs = []
        for group_id in GROUP_IDS:
            real = np.flatnonzero((group_ids == group_id) & (true_labels == 0))
            fake = np.flatnonzero((group_ids == group_id) & (true_labels == 1))
            sampled_real = rng.choice(real, size=20, replace=True)
            sampled_fake = rng.choice(fake, size=20, replace=True)
            sampled = np.concatenate([sampled_real, sampled_fake])
            y = true_labels[sampled]
            patch_aucs.append(roc_auc_score(y, patch_scores[sampled]))
            p3_aucs.append(roc_auc_score(y, p3_scores[sampled]))
        deltas[replicate] = float(np.mean(patch_aucs) - np.mean(p3_aucs))
    interval = tuple(float(value) for value in np.quantile(deltas, [0.025, 0.975], method="linear"))
    return deltas, interval


def permuted_labels(true_labels: np.ndarray, group_ids: np.ndarray, replicate: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + replicate)
    assigned = true_labels.copy()
    for group_id in GROUP_IDS:
        idx = np.flatnonzero(group_ids == group_id)
        assigned[idx] = rng.permutation(true_labels[idx])
        if Counter(assigned[idx].tolist()) != {0: 20, 1: 20}:
            raise ProtocolViolation("label permutation broke 20/20 group balance")
    return assigned


def fit_logistic_fold(
    features: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    heldout: str,
    fold_index: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    test = group_ids == heldout
    train = ~test
    mean = features[train].mean(axis=0)
    std = np.maximum(features[train].std(axis=0, ddof=0), 1e-12)
    classifier = LogisticRegression(
        penalty="l2", C=1.0, solver="lbfgs", max_iter=1000,
        random_state=SEED + fold_index,
    )
    classifier.fit((features[train] - mean) / std, labels[train])
    if int(classifier.n_iter_[0]) >= int(classifier.max_iter):
        raise ProtocolViolation(
            f"negative-control logistic did not converge in fold {fold_index}: "
            f"n_iter={classifier.n_iter_[0]}"
        )
    scores = classifier.predict_proba((features[test] - mean) / std)[:, 1]
    audit = {
        "mean": mean.astype(np.float64, copy=True),
        "std": std.astype(np.float64, copy=True),
        "coef": classifier.coef_[0].astype(np.float64, copy=True),
        "intercept": np.asarray(float(classifier.intercept_[0]), dtype=np.float64),
        "n_iter": np.asarray(int(classifier.n_iter_[0]), dtype=np.int64),
    }
    return scores, audit


def metadata_logo_scores(
    metadata: np.ndarray, labels: np.ndarray, group_ids: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    output = np.full(len(labels), np.nan, dtype=np.float64)
    audits: list[dict[str, np.ndarray]] = []
    for fold_index, heldout in enumerate(GROUP_IDS):
        test = group_ids == heldout
        scores, audit = fit_logistic_fold(
            metadata, labels, group_ids, heldout, fold_index
        )
        output[test] = scores
        audits.append(audit)
    audit = {
        key: np.stack([item[key] for item in audits])
        for key in ("mean", "std", "coef", "intercept", "n_iter")
    }
    return output, audit


def configure_determinism() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_backbone(weight_path: Path, ledger: AccessLedger) -> torch.nn.Module:
    ledger.model_construct()
    import timm

    os.environ["HF_HUB_OFFLINE"] = "1"
    model = timm.create_model(
        "resnet50.a1_in1k",
        pretrained=True,
        pretrained_cfg_overlay={"file": str(weight_path)},
    )
    if not hasattr(model, "layer3"):
        raise ProtocolViolation("full ResNet50 lacks the registered layer3 hook point")
    if int(getattr(model, "num_classes", -1)) != 1000:
        raise ProtocolViolation("full ResNet50 classifier is not 1000-way ImageNet")
    model.eval().requires_grad_(False)
    return model.to("cuda:0")


def _residual_summary(values: np.ndarray) -> np.ndarray:
    absolute = np.abs(values)
    return np.asarray(
        [absolute.mean(), np.sqrt(np.mean(values * values)), np.quantile(absolute, 0.9, method="linear")],
        dtype=np.float64,
    )


def codec_negative_control_features(rgb_01: np.ndarray, base_metadata: np.ndarray) -> np.ndarray:
    """Fixed 41D codec/resampling negative-control vector.

    These features are never supplied to the patch head.  They are evaluated
    only by train-fold-standardized LOGO logistic regression.
    """
    if rgb_01.shape != (224, 224, 3):
        raise ValueError("codec audit expects a 224x224 RGB image")
    y = (
        0.299 * rgb_01[..., 0]
        + 0.587 * rgb_01[..., 1]
        + 0.114 * rgb_01[..., 2]
    ).astype(np.float64)
    dx = y[:, 1:] - y[:, :-1]
    dy = y[1:, :] - y[:-1, :]
    laplacian = (
        y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
        - 4.0 * y[1:-1, 1:-1]
    )
    padded = np.pad(y, 1, mode="reflect")
    kernel = np.asarray((1.0, 2.0, 1.0), dtype=np.float64)
    blur = sum(
        kernel[row] * kernel[column] * padded[row : row + 224, column : column + 224]
        for row in range(3)
        for column in range(3)
    ) / 16.0
    highpass = y - blur
    residual = np.concatenate([
        _residual_summary(dx),
        _residual_summary(dy),
        _residual_summary(laplacian),
        _residual_summary(highpass),
    ])

    horizontal_energy = np.asarray([
        np.mean(dx[:, np.flatnonzero((np.arange(1, 224) % 8) == phase)] ** 2)
        for phase in range(8)
    ])
    vertical_energy = np.asarray([
        np.mean(dy[np.flatnonzero((np.arange(1, 224) % 8) == phase), :] ** 2)
        for phase in range(8)
    ])
    epsilon = 1e-12
    phase_log_ratios = np.concatenate([
        np.log((horizontal_energy + epsilon) / (horizontal_energy.mean() + epsilon)),
        np.log((vertical_energy + epsilon) / (vertical_energy.mean() + epsilon)),
    ])

    window = np.outer(np.hanning(224), np.hanning(224))
    spectrum = np.fft.fftshift(np.fft.fft2((y - y.mean()) * window))
    power = (np.abs(spectrum) ** 2) / float(224 * 224) ** 2
    frequencies = np.fft.fftshift(np.fft.fftfreq(224))
    fy, fx = np.meshgrid(frequencies, frequencies, indexing="ij")
    radius = np.sqrt(fx * fx + fy * fy)
    edges = np.asarray((0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.71))
    radial_log_energy = np.asarray([
        np.log(power[(radius >= low) & (radius < high)].mean() + epsilon)
        for low, high in zip(edges[:-1], edges[1:])
    ])
    output = np.concatenate([base_metadata, residual, phase_log_ratios, radial_log_energy])
    if output.shape != (41,) or not np.isfinite(output).all():
        raise ProtocolViolation("codec negative-control vector is non-finite or wrong-sized")
    return output.astype(np.float64, copy=False)


def preprocess_image(
    path: str, ledger: AccessLedger
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, str]:
    ledger.image_open(path)
    # Hash and decode the exact same byte buffer: this binds the executed input
    # without a second source-image read or a path/content TOCTOU gap.
    with Path(path).open("rb") as handle:
        source_bytes = handle.read()
    source_sha256 = sha256_bytes(source_bytes)
    ledger.image_files_hashed += 1
    with Image.open(io.BytesIO(source_bytes)) as source:
        rgb = source.convert("RGB")
    ledger.image_files_decoded += 1
    width, height = rgb.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    rgb = rgb.crop((left, top, left + side, top + side))
    rgb = rgb.resize((259, 259), resample=Image.Resampling.BICUBIC)
    rgb = rgb.crop((17, 17, 241, 241))
    buffer = io.BytesIO()
    rgb.save(
        buffer, format="JPEG", quality=75, subsampling=2,
        optimize=False, progressive=False,
    )
    jpeg_bytes = buffer.getvalue()
    with Image.open(io.BytesIO(jpeg_bytes)) as decoded:
        final_rgb = decoded.convert("RGB").copy()
    array = np.asarray(final_rgb, dtype=np.float32) / 255.0
    means = array.mean(axis=(0, 1), dtype=np.float64)
    variances = array.var(axis=(0, 1), dtype=np.float64, ddof=0)
    metadata = np.concatenate(([float(len(jpeg_bytes))], means, variances)).astype(np.float64)
    codec_features = codec_negative_control_features(array, metadata)
    tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
    return (tensor - mean) / std, metadata, codec_features, source_sha256


def forward_with_layer3_capture(
    model: torch.nn.Module, images: torch.Tensor, ledger: AccessLedger
) -> tuple[torch.Tensor, torch.Tensor]:
    captured: list[torch.Tensor] = []

    def hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured.append(output)

    handle = model.layer3.register_forward_hook(hook)
    try:
        ledger.model_forward(len(images))
        with torch.inference_mode():
            classifier_logits = model(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ProtocolViolation("layer3 hook must fire exactly once per forward")
    return captured[0], classifier_logits


def extract_features(
    rows: list[dict[str, str]], model: torch.nn.Module, ledger: AccessLedger,
    *, batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    metadata: list[np.ndarray] = []
    codec_features: list[np.ndarray] = []
    source_hashes: list[str] = []
    semantic_logits: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        prepared = [preprocess_image(row["path"], ledger) for row in batch_rows]
        images = torch.stack([item[0] for item in prepared]).to("cuda:0")
        feature_map, classifier_logits = forward_with_layer3_capture(
            model, images, ledger
        )
        if tuple(feature_map.shape[1:]) != (1024, 14, 14):
            raise ProtocolViolation(f"feature shape changed: {tuple(feature_map.shape)}")
        if tuple(classifier_logits.shape) != (len(batch_rows), 1000):
            raise ProtocolViolation(
                f"semantic classifier shape changed: {tuple(classifier_logits.shape)}"
            )
        patches = feature_map.permute(0, 2, 3, 1).reshape(len(batch_rows), 196, 1024)
        features.append(patches.detach().cpu().float().numpy())
        semantic_logits.append(classifier_logits.detach().cpu().float().numpy())
        metadata.extend(item[1] for item in prepared)
        codec_features.extend(item[2] for item in prepared)
        source_hashes.extend(item[3] for item in prepared)
    result = np.concatenate(features, axis=0).astype(np.float32, copy=False)
    meta = np.stack(metadata).astype(np.float64, copy=False)
    codec = np.stack(codec_features).astype(np.float64, copy=False)
    semantic = np.concatenate(semantic_logits).astype(np.float32, copy=False)
    if (
        result.shape != (240, 196, 1024)
        or meta.shape != (240, 7)
        or codec.shape != (240, 41)
        or semantic.shape != (240, 1000)
    ):
        raise ProtocolViolation(
            f"extracted arrays have wrong shapes: {result.shape}, {meta.shape}, "
            f"{codec.shape}, {semantic.shape}"
        )
    validate_source_image_hashes(source_hashes, expected_count=240)
    return result, meta, codec, semantic, np.asarray(source_hashes, dtype="U64")


def validate_source_image_hashes(
    source_hashes: Sequence[str], *, expected_count: int
) -> None:
    if len(source_hashes) != expected_count or any(
        len(value) != 64 or any(character not in "0123456789abcdef" for character in value)
        for value in source_hashes
    ):
        raise ProtocolViolation("source-image content hash audit failed")
    if len(set(source_hashes)) != expected_count:
        duplicates = sorted(
            value for value, count in Counter(source_hashes).items() if count > 1
        )
        raise ProtocolViolation(
            "duplicate source-image content detected before head fit: "
            f"{duplicates[:5]}"
        )


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_execution_ledger(ledger: AccessLedger, rows: list[dict[str, str]]) -> None:
    expected_paths = [row["path"] for row in rows]
    observed = {
        "model_constructed": ledger.model_constructed,
        "model_forward_calls": ledger.model_forward_calls,
        "images_forwarded": ledger.images_forwarded,
        "image_files_hashed": ledger.image_files_hashed,
        "image_files_decoded": ledger.image_files_decoded,
    }
    expected = {
        "model_constructed": 1,
        "model_forward_calls": 15,
        "images_forwarded": 240,
        "image_files_hashed": 240,
        "image_files_decoded": 240,
    }
    if observed != expected or ledger.image_paths_opened != expected_paths:
        raise ProtocolViolation(
            f"execution access invariant failed: {observed} != {expected}; "
            f"path_order_match={ledger.image_paths_opened == expected_paths}"
        )


def execute_protocol(context: PreflightContext, output: Path, *, authorized: bool) -> dict[str, Any]:
    hard_deny_chameleon(output, "output directory")
    if not authorized:
        raise ExecutionNotAuthorized("use --execute-locked-protocol after independent review")
    if os.path.normcase(os.path.abspath(output)) != os.path.normcase(os.path.abspath(DEFAULT_OUTPUT)):
        raise ProtocolViolation(f"output path drift: {output} != {DEFAULT_OUTPUT}")
    if output.exists():
        raise ProtocolViolation(f"refusing to reuse or overwrite an existing run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stale_staging = sorted(output.parent.glob(f".{output.name}.staging.*"))
    if stale_staging:
        raise ProtocolViolation(
            "stale incomplete PATCH-MIL staging directory requires manual audit: "
            + ", ".join(str(path) for path in stale_staging)
        )
    staging = output.with_name(f".{output.name}.staging.{os.getpid()}")
    staging.mkdir()
    atomic_write_json(staging / "RUN_STATE.json", {
        "status": "INCOMPLETE",
        "pid": os.getpid(),
        "final_output": str(output),
    })
    configure_determinism()
    ledger = AccessLedger(authorized=True)
    model = build_backbone(context.weight_path, ledger)
    # Close the pre-hash/model-load TOCTOU window before the first image open.
    weight_after_load = sha256_file(context.weight_path)
    if weight_after_load != EXPECTED_WEIGHT_SHA256:
        raise ProtocolViolation("weight changed while the backbone was being constructed")
    feature_np, metadata, codec_features, semantic_logits, source_hashes = extract_features(
        context.manifest_rows, model, ledger, batch_size=16
    )
    validate_execution_ledger(ledger, context.manifest_rows)
    np.savez_compressed(
        staging / "features.npz",
        features=feature_np,
        jpeg_metadata=metadata,
        codec_negative_control_features=codec_features,
        semantic_imagenet_logits=semantic_logits,
        manifest_row_ids=np.arange(240, dtype=np.int64),
        manifest_sha256=np.asarray(EXPECTED_MANIFEST_SHA256),
        protocol_canonical_sha256=np.asarray(context.protocol_canonical_sha256),
        selection_sha256=np.asarray(
            [row["selection_sha256"] for row in context.manifest_rows], dtype="U64"
        ),
        source_image_sha256=source_hashes,
    )

    device_features = torch.from_numpy(feature_np).to("cuda:0")
    true_labels = np.asarray([row["label"] == "fake" for row in context.manifest_rows], dtype=np.int64)
    group_ids = np.asarray([row["group_id"] for row in context.manifest_rows], dtype=object)
    p3_scores = np.asarray([float(row["S_P3"]) for row in context.manifest_rows], dtype=np.float64)
    patch_scores, fits = train_logo(device_features, true_labels, true_labels, group_ids, steps=300)
    # Exact algebraic GAP optimization: mean the frozen 196 patch features once,
    # then train on a one-patch tensor.  This is identical to averaging 196
    # linear logits at every step and avoids needless repeated MACs.
    gap_features = device_features.mean(dim=1, keepdim=True)
    gap_scores, gap_fits = train_logo(
        gap_features, true_labels, true_labels, group_ids, steps=300, top_k=1
    )
    patch_by_generator = group_aucs(patch_scores, true_labels, group_ids)
    p3_by_generator = group_aucs(p3_scores, true_labels, group_ids)
    patch_macro = float(np.mean(list(patch_by_generator.values())))
    p3_macro = float(np.mean(list(p3_by_generator.values())))
    gap_by_generator = group_aucs(gap_scores, true_labels, group_ids)
    gap_macro = float(np.mean(list(gap_by_generator.values())))
    _, interval = paired_bootstrap_delta(patch_scores, p3_scores, true_labels, group_ids)
    _, gap_interval = paired_bootstrap_delta(
        patch_scores, gap_scores, true_labels, group_ids
    )
    metadata_scores, metadata_fit = metadata_logo_scores(metadata, true_labels, group_ids)
    metadata_by_generator = group_aucs(metadata_scores, true_labels, group_ids)
    metadata_macro = float(np.mean(list(metadata_by_generator.values())))
    metadata_two_sided = two_sided_aucs(metadata_by_generator)
    metadata_two_sided_macro = float(np.mean(list(metadata_two_sided.values())))
    codec_scores, codec_fit = metadata_logo_scores(codec_features, true_labels, group_ids)
    codec_by_generator = group_aucs(codec_scores, true_labels, group_ids)
    codec_macro = float(np.mean(list(codec_by_generator.values())))
    codec_two_sided = two_sided_aucs(codec_by_generator)
    codec_two_sided_macro = float(np.mean(list(codec_two_sided.values())))
    semantic_scores, semantic_fit = metadata_logo_scores(
        semantic_logits, true_labels, group_ids
    )
    semantic_by_generator = group_aucs(semantic_scores, true_labels, group_ids)
    semantic_macro = float(np.mean(list(semantic_by_generator.values())))
    semantic_two_sided = two_sided_aucs(semantic_by_generator)
    semantic_two_sided_macro = float(np.mean(list(semantic_two_sided.values())))

    preliminary_gates = {
        "macro_gain_over_p3_at_least_0_02": bool(patch_macro - p3_macro >= 0.02),
        "p3_bootstrap_lower_strictly_positive": bool(interval[0] > 0.0),
        "every_generator_auc_strictly_above_0_60": bool(
            all(value > 0.60 for value in patch_by_generator.values())
        ),
        "patch_macro_gain_over_gap_at_least_0_02": bool(
            patch_macro - gap_macro >= 0.02
        ),
        "gap_bootstrap_lower_strictly_positive": bool(gap_interval[0] > 0.0),
        "base7_metadata_two_sided_macro_at_most_0_60": bool(
            metadata_two_sided_macro <= 0.60
        ),
        "codec_two_sided_macro_at_most_0_60": bool(codec_two_sided_macro <= 0.60),
        "codec_two_sided_each_generator_at_most_0_70": bool(
            max(codec_two_sided.values()) <= 0.70
        ),
        "semantic_two_sided_macro_at_most_0_60": bool(
            semantic_two_sided_macro <= 0.60
        ),
        "semantic_two_sided_each_generator_at_most_0_70": bool(
            max(semantic_two_sided.values()) <= 0.70
        ),
    }
    permutation_macros: list[float] = []
    if prior_gates_allow_permutation(preliminary_gates):
        for replicate in range(20):
            assigned = permuted_labels(true_labels, group_ids, replicate)
            perm_scores, _ = train_logo(
                device_features, true_labels, assigned, group_ids,
                steps=300, top_k=TOP_K,
            )
            permutation_macros.append(macro_auc(perm_scores, true_labels, group_ids))
        permutation_status = "completed"
        permutation_mean: float | None = float(np.mean(permutation_macros))
        permutation_gate: bool | None = bool(0.45 <= permutation_mean <= 0.55)
    else:
        permutation_status = "not_run_due_to_irreversible_prior_gate_failure"
        permutation_mean = None
        permutation_gate = None

    source_hash_path = staging / "source_image_hashes.csv"
    with source_hash_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["manifest_row_id", "path", "source_image_sha256"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row, source_hash in zip(context.manifest_rows, source_hashes):
            writer.writerow({
                "manifest_row_id": row["manifest_row_id"],
                "path": row["path"],
                "source_image_sha256": str(source_hash),
            })

    score_path = staging / "scores.csv"
    with score_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(context.manifest_rows[0]) + [
            "source_image_sha256", "patch_mil_oof", "gap_oof",
            "base7_metadata_logistic_oof", "codec_logistic_oof",
            "semantic_logistic_oof",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row, source_hash, patch, gap, meta_score, codec_score, semantic_score in zip(
            context.manifest_rows, source_hashes, patch_scores, gap_scores,
            metadata_scores, codec_scores, semantic_scores,
        ):
            writer.writerow({
                **row,
                "source_image_sha256": str(source_hash),
                "patch_mil_oof": repr(float(patch)),
                "gap_oof": repr(float(gap)),
                "base7_metadata_logistic_oof": repr(float(meta_score)),
                "codec_logistic_oof": repr(float(codec_score)),
                "semantic_logistic_oof": repr(float(semantic_score)),
            })
    np.savez(
        staging / "heads.npz",
        patch_w=np.stack([fit.w for fit in fits]),
        patch_b=np.asarray([fit.b for fit in fits], dtype=np.float32),
        gap_w=np.stack([fit.w for fit in gap_fits]),
        gap_b=np.asarray([fit.b for fit in gap_fits], dtype=np.float32),
        heldout_group=np.asarray(GROUP_IDS),
        manifest_sha256=np.asarray(EXPECTED_MANIFEST_SHA256),
        protocol_canonical_sha256=np.asarray(context.protocol_canonical_sha256),
    )
    np.savez_compressed(
        staging / "control_models.npz",
        heldout_group=np.asarray(GROUP_IDS),
        base7_mean=metadata_fit["mean"],
        base7_std=metadata_fit["std"],
        base7_coef=metadata_fit["coef"],
        base7_intercept=metadata_fit["intercept"],
        base7_n_iter=metadata_fit["n_iter"],
        codec_mean=codec_fit["mean"],
        codec_std=codec_fit["std"],
        codec_coef=codec_fit["coef"],
        codec_intercept=codec_fit["intercept"],
        codec_n_iter=codec_fit["n_iter"],
        semantic_mean=semantic_fit["mean"],
        semantic_std=semantic_fit["std"],
        semantic_coef=semantic_fit["coef"],
        semantic_intercept=semantic_fit["intercept"],
        semantic_n_iter=semantic_fit["n_iter"],
        manifest_sha256=np.asarray(EXPECTED_MANIFEST_SHA256),
        protocol_canonical_sha256=np.asarray(context.protocol_canonical_sha256),
    )

    atomic_write_json(staging / "RUN_STATE.json", {
        "status": "COMPLETE_PENDING_ATOMIC_PUBLISH",
        "pid": os.getpid(),
        "final_output": str(output),
    })
    artifact_hashes = {
        name: sha256_file(staging / name)
        for name in (
            "features.npz", "heads.npz", "scores.csv",
            "control_models.npz", "source_image_hashes.csv", "RUN_STATE.json",
        )
    }

    delta = patch_macro - p3_macro
    gates: dict[str, bool | None] = {
        **preliminary_gates,
        "permutation_mean_in_closed_0_45_0_55": permutation_gate,
    }
    overall_go = bool(all(preliminary_gates.values()) and permutation_gate is True)
    metrics = {
        "status": "go" if overall_go else "no_go_stop",
        "claim_boundary": "historical supervised GenImage development only",
        "manifest_provenance_audit": manifest_provenance_audit(context.manifest_rows),
        "protocol_file_sha256": context.protocol_file_sha256,
        "protocol_canonical_sha256": context.protocol_canonical_sha256,
        "manifest_sha256": sha256_file(context.manifest_path),
        "weight_sha256": sha256_file(context.weight_path),
        "runner_sha256": sha256_file(__file__),
        "output_artifact_sha256": artifact_hashes,
        "environment": context.environment,
        "patch_auc_by_generator": patch_by_generator,
        "patch_macro_auc": patch_macro,
        "p3_auc_by_generator": p3_by_generator,
        "p3_macro_auc": p3_macro,
        "patch_minus_p3_macro": delta,
        "paired_bootstrap_delta_ci95": list(interval),
        "gap_auc_by_generator": gap_by_generator,
        "gap_macro_auc": gap_macro,
        "patch_minus_gap_macro": patch_macro - gap_macro,
        "patch_minus_gap_paired_bootstrap_delta_ci95": list(gap_interval),
        "base7_metadata_logistic_raw_auc_by_generator": metadata_by_generator,
        "base7_metadata_logistic_raw_macro_auc": metadata_macro,
        "base7_metadata_logistic_two_sided_auc_by_generator": metadata_two_sided,
        "base7_metadata_logistic_two_sided_macro_auc": metadata_two_sided_macro,
        "codec_logistic_raw_auc_by_generator": codec_by_generator,
        "codec_logistic_raw_macro_auc": codec_macro,
        "codec_logistic_two_sided_auc_by_generator": codec_two_sided,
        "codec_logistic_two_sided_macro_auc": codec_two_sided_macro,
        "semantic_logistic_raw_auc_by_generator": semantic_by_generator,
        "semantic_logistic_raw_macro_auc": semantic_macro,
        "semantic_logistic_two_sided_auc_by_generator": semantic_two_sided,
        "semantic_logistic_two_sided_macro_auc": semantic_two_sided_macro,
        "control_logistic_n_iter": {
            "base7": metadata_fit["n_iter"].tolist(),
            "codec": codec_fit["n_iter"].tolist(),
            "semantic": semantic_fit["n_iter"].tolist(),
        },
        "label_permutation_status": permutation_status,
        "label_permutation_macro_aurocs": permutation_macros,
        "label_permutation_macro_mean": permutation_mean,
        "patch_initial_hardmax_audits": [fit.initial_audit for fit in fits],
        "patch_final_group_losses": [fit.final_group_losses for fit in fits],
        "gap_initial_hardmax_audits": [fit.initial_audit for fit in gap_fits],
        "gap_final_group_losses": [fit.final_group_losses for fit in gap_fits],
        "gates": gates,
        "access_ledger": asdict(ledger),
    }
    atomic_write_json(staging / "metrics.json", metrics)

    # Recheck every mutable registered artifact before publishing the staging
    # directory.  A mismatch leaves no final run directory.
    end_hashes = {
        "protocol": sha256_file(context.protocol_path),
        "external_lock": sha256_file(context.lock_path),
        "manifest": sha256_file(context.manifest_path),
        "weight": sha256_file(context.weight_path),
        "runner": sha256_file(context.runner_path),
        **{
            name: sha256_file(path)
            for name, path in context.auxiliary_paths.items()
        },
    }
    expected_end_hashes = {
        "protocol": context.protocol_file_sha256,
        "external_lock": context.lock_file_sha256,
        "manifest": EXPECTED_MANIFEST_SHA256,
        "weight": EXPECTED_WEIGHT_SHA256,
        "runner": context.protocol["implementation"]["runner_sha256"],
        **context.auxiliary_hashes,
    }
    if end_hashes != expected_end_hashes:
        raise ProtocolViolation(
            f"registered artifact changed during execution: {end_hashes} != {expected_end_hashes}"
        )
    run_lock: dict[str, Any] = {
        "name": "PATCH-MIL-P0-v0.1-run-artifacts",
        "locked": True,
        "files": {
            **artifact_hashes,
            "metrics.json": sha256_file(staging / "metrics.json"),
        },
        "registered_inputs_at_publish": end_hashes,
        "canonical_sha256_excluding_self": None,
    }
    run_lock["canonical_sha256_excluding_self"] = canonical_self_sha256(
        run_lock, ("canonical_sha256_excluding_self",)
    )
    atomic_write_json(staging / "RUN_ARTIFACTS_LOCK.json", run_lock)
    os.replace(staging, output)
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute-locked-protocol", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    context = verify_preflight(args.protocol, args.lock)
    if not args.execute_locked_protocol:
        print(json.dumps({
            "status": "preflight_passed_no_image_or_model_execution",
            "protocol_canonical_sha256": context.protocol_canonical_sha256,
            "manifest_rows": len(context.manifest_rows),
            "manifest_provenance_audit": manifest_provenance_audit(context.manifest_rows),
            "image_files_opened": 0,
            "model_forwards": 0,
        }, indent=2))
        return 0
    metrics = execute_protocol(context, args.output, authorized=True)
    print(json.dumps({"status": metrics["status"], "metrics": str(args.output / "metrics.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
