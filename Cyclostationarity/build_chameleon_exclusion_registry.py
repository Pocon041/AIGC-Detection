from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cyclo_pilot.csd import sha256


def recursive_paths(value: object):
    if isinstance(value, dict):
        if "path" in value:
            yield str(value["path"]), value.get("sha256")
        for child in value.values():
            yield from recursive_paths(child)
    elif isinstance(value, list):
        for child in value:
            yield from recursive_paths(child)


def main() -> None:
    output = Path(
        "outputs/hybrid_r0d_confirmation/"
        "prior_chameleon_exclusion_registry.json"
    )
    source_files = []
    records: dict[str, str] = {}
    for path in sorted(Path("outputs").rglob("*.json")):
        if output.parent in path.parents:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        used = False
        for path_string, digest in recursive_paths(payload):
            candidate = Path(path_string)
            if "chameleon" not in str(candidate).lower():
                continue
            if not candidate.is_file():
                continue
            normalized = str(candidate.resolve()).lower()
            records[normalized] = (
                str(digest).lower()
                if digest
                else sha256(candidate).lower()
            )
            used = True
        if used:
            source_files.append(
                {"path": str(path), "sha256": sha256(path)}
            )
    for path in sorted(Path("outputs").rglob("*.csv")):
        try:
            header = pd.read_csv(path, nrows=0).columns
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        if "path" not in header:
            continue
        frame = pd.read_csv(path, usecols=["path"])
        used = False
        for path_string in frame["path"].dropna().astype(str).unique():
            candidate = Path(path_string)
            if "chameleon" not in str(candidate).lower():
                continue
            if not candidate.is_file():
                continue
            normalized = str(candidate.resolve()).lower()
            if normalized not in records:
                records[normalized] = sha256(candidate).lower()
            used = True
        if used:
            source_files.append(
                {"path": str(path), "sha256": sha256(path)}
            )
    payload = {
        "built_before_new_confirmation_scores": True,
        "source_files": source_files,
        "records": [
            {"path": path, "sha256": digest}
            for path, digest in sorted(records.items())
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "path": str(output),
                "sha256": sha256(output),
                "source_file_count": len(source_files),
                "excluded_path_count": len(records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
