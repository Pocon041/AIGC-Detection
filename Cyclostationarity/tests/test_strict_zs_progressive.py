import json
from pathlib import Path

from train_strict_zs_progressive import (
    assert_no_target_paths,
    stage_rows,
)


def synthetic_rows() -> list[dict[str, object]]:
    rows = []
    for group in ("real:a", "real:b", "fake:c"):
        for rank in range(8):
            rows.append(
                {
                    "path": f"D:\\data\\{group}\\{rank}.png",
                    "label": int(group.startswith("fake")),
                    "group": group,
                    "rank_in_group": rank,
                    "group_count": 8,
                }
            )
    return rows


def test_progressive_stage_rows_are_nested_and_reach_full() -> None:
    rows = synthetic_rows()
    quarter = stage_rows(rows, 0.25)
    half = stage_rows(rows, 0.5)
    full = stage_rows(rows, 1.0)
    q = {str(row["path"]) for row in quarter}
    h = {str(row["path"]) for row in half}
    f = {str(row["path"]) for row in full}
    assert len(quarter) == 6
    assert len(half) == 12
    assert len(full) == 24
    assert q < h < f


def test_target_path_guard_rejects_chameleon() -> None:
    rows = [{"path": "D:\\Chameleon\\test\\0_real\\x.jpg"}]
    try:
        assert_no_target_paths(rows, "chameleon")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Target-source path was not rejected")


def test_protocol_uses_only_non_target_real_calibration() -> None:
    protocol_path = (
        Path(__file__).resolve().parents[1]
        / "strict_zs_full_v1_protocol.json"
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    allowed = set(
        protocol["threshold_calibration"]["allowed_sources"]
    )
    assert allowed == {"coco_train", "lsun"}
    assert protocol["target_isolation"]["training_images"] == 0
    assert protocol["target_isolation"]["calibration_images"] == 0
