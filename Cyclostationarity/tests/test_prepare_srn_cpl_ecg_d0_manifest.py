from __future__ import annotations

import inspect
import importlib
from pathlib import Path

import pandas as pd
import pytest

import prepare_srn_cpl_ecg_d0_manifest as builder


def _sha(index: int) -> str:
    return f"{index:064x}"


def _row(
    index: int,
    source: str = "imagenet",
    *,
    path: str | None = None,
    phash: int | None = None,
) -> dict[str, str]:
    return {
        "path": path or rf"D:\real\{source}\{index:05d}.png",
        "source": source,
        "content_sha256": _sha(index + 1),
        "phash64": f"{(phash if phash is not None else index):016x}",
        "label": "real",
    }


def _canonical(rows: list[dict[str, str]], name: str = "test") -> pd.DataFrame:
    return builder.canonicalize_identity_frame(pd.DataFrame(rows), name)


def test_normalized_path_identity_is_windows_case_and_separator_stable() -> None:
    assert builder.normalize_path(r"D:\REAL\x\..\A.png") == builder.normalize_path(
        "d:/real/A.PNG"
    )


def test_historical_filter_excludes_path_sha_and_phash_radius_inclusively() -> None:
    cross = _canonical([_row(10, path=r"D:\history\same.png", phash=0)])
    registry = builder.make_exclusion_registry(cross)
    rows = [
        _row(100, path=r"d:/HISTORY/SAME.PNG", phash=(1 << 9) - 1),
        {**_row(101, phash=(1 << 9) - 1), "content_sha256": _sha(11)},
        _row(102, phash=(1 << 8) - 1),
        _row(103, phash=(1 << 9) - 1),
    ]
    parent = _canonical(rows)
    filtered, audit = builder.filter_historical_overlap(parent, registry)
    assert filtered["path"].tolist() == [rows[3]["path"]]
    assert audit["excluded_union"] == 3
    assert audit["reason_counts_nonexclusive"] == {
        "content_sha256": 1,
        "normalized_path": 1,
        "phash_hamming_le_8": 1,
    }


def test_seeded_selection_key_is_input_order_independent() -> None:
    rows = [_row(index, phash=index << 12) for index in range(20)]
    left = _canonical(rows)
    right = _canonical(list(reversed(rows)))
    # Parent-row indices are provenance and intentionally differ; selection
    # identity/order does not.
    left_order = sorted(
        left.to_dict("records"),
        key=lambda row: builder.selection_key(
            row["path"], row["source"], row["_sha256"], builder.SELECTION_SEED
        ),
    )
    right_order = sorted(
        right.to_dict("records"),
        key=lambda row: builder.selection_key(
            row["path"], row["source"], row["_sha256"], builder.SELECTION_SEED
        ),
    )
    assert [row["_sha256"] for row in left_order] == [
        row["_sha256"] for row in right_order
    ]


def test_small_end_to_end_role_selection_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(builder, "INTERNAL_SOURCES", ("a", "b"))
    monkeypatch.setattr(
        builder,
        "ROLE_COUNTS",
        (("model_train", 2), ("conditional_gate", 1)),
    )
    monkeypatch.setattr(builder, "INTERNAL_ROWS_PER_SOURCE", 3)
    monkeypatch.setattr(builder, "EXTERNAL_ROWS", 1)
    # Unit vectors have mutual Hamming distance two, so use complementary
    # 16-bit blocks separated into non-overlapping locations instead.
    phashes = [
        0x0000000000000000,
        0x000000000000FFFF,
        0x00000000FFFF0000,
        0x0000FFFF00000000,
        0xFFFF000000000000,
        0xFFFFFFFF00000000,
        0x00000000FFFFFFFF,
    ]
    rows = [
        _row(100 + index, source="a", phash=phashes[index])
        for index in range(3)
    ]
    rows += [
        _row(200 + index, source="b", phash=phashes[3 + index])
        for index in range(3)
    ]
    rows += [_row(300, source=builder.EXTERNAL_SOURCE, phash=phashes[6])]
    canonical = _canonical(rows)
    selected_left, _ = builder.select_fresh_roles(canonical)
    selected_right, _ = builder.select_fresh_roles(
        canonical.sample(frac=1.0, random_state=4).reset_index(drop=True)
    )
    internal_left = selected_left.loc[
        ~selected_left["source"].eq(builder.EXTERNAL_SOURCE)
    ]
    internal_right = selected_right.loc[
        ~selected_right["source"].eq(builder.EXTERNAL_SOURCE)
    ]
    assert internal_left[["source", "path", "role"]].to_dict("records") == (
        internal_right[["source", "path", "role"]].to_dict("records")
    )
    assert internal_left.groupby(["source", "role"]).size().to_dict() == {
        ("a", "conditional_gate"): 1,
        ("a", "model_train"): 2,
        ("b", "conditional_gate"): 1,
        ("b", "model_train"): 2,
    }


def test_audit_rejects_historical_overlap_even_if_manifest_counts_are_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(builder, "INTERNAL_SOURCES", ("a",))
    monkeypatch.setattr(builder, "ROLE_COUNTS", (("model_train", 1),))
    monkeypatch.setattr(builder, "INTERNAL_ROWS_PER_SOURCE", 1)
    monkeypatch.setattr(builder, "EXTERNAL_ROWS", 1)
    selected = pd.DataFrame(
        [
            {
                "row_index": 0,
                "path": r"D:\real\a.png",
                "normalized_path": builder.normalize_path(r"D:\real\a.png"),
                "source": "a",
                "role": "model_train",
                "label": "real",
                "content_sha256": _sha(1),
                "phash64": f"{0:016x}",
                "selection_seed": builder.SELECTION_SEED,
                "selection_order_within_source": 0,
                "role_order_within_source": 0,
                "parent_row_index": 0,
            },
            {
                "row_index": 1,
                "path": r"D:\real\external.png",
                "normalized_path": builder.normalize_path(r"D:\real\external.png"),
                "source": builder.EXTERNAL_SOURCE,
                "role": builder.EXTERNAL_ROLE,
                "label": "real",
                "content_sha256": _sha(2),
                "phash64": f"{(2**64 - 1):016x}",
                "selection_seed": builder.SELECTION_SEED,
                "selection_order_within_source": 0,
                "role_order_within_source": 0,
                "parent_row_index": 1,
            },
        ]
    )
    cross = _canonical([_row(0, path=r"d:/REAL/A.PNG", phash=123)])
    registry = builder.make_exclusion_registry(cross)
    with pytest.raises(RuntimeError, match="historical crosswalk"):
        builder.audit_selected_manifest(selected, registry)


def test_fixed_protocol_constants_and_parent_hashes_match_workspace() -> None:
    assert dict(builder.ROLE_COUNTS) == {
        "model_train": 64,
        "conditional_gate": 32,
        "score_fit": 64,
        "threshold_calibration": 64,
        "internal_heldout": 64,
    }
    assert builder.INTERNAL_ROWS_PER_SOURCE == 288
    assert builder.EXTERNAL_ROWS == 100
    assert builder.PHASH_HAMMING_EXCLUSION_RADIUS == 8
    assert builder.sha256_file(builder.PARENT_MANIFEST) == (
        builder.EXPECTED_PARENT_SHA256
    )
    assert builder.sha256_file(builder.EXCLUSION_CROSSWALK) == (
        builder.EXPECTED_CROSSWALK_SHA256
    )


def test_builder_has_no_image_decode_or_arbitrary_dataset_surface() -> None:
    source = inspect.getsource(builder).casefold()
    assert "image.open" not in source
    assert "from pil" not in source
    assert "import pil" not in source
    assert "glob(" not in source
    assert "rglob(" not in source
    assert "argparse" not in source
    assert 'add_argument("--dataset' not in source
    assert builder.OUTPUT_MANIFEST.name == "fresh_real_manifest.csv"


def test_import_does_not_create_formal_output() -> None:
    paths = (Path(builder.OUTPUT_MANIFEST), Path(builder.OUTPUT_AUDIT))

    def state(path: Path) -> tuple[bool, str | None]:
        return (
            path.exists(),
            builder.sha256_file(path) if path.is_file() else None,
        )

    before = [state(path) for path in paths]
    importlib.reload(builder)
    after = [state(path) for path in paths]
    assert after == before
