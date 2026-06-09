"""Rebuild the processed-dataset manifest from existing artifacts.

This script does not generate data. It scans existing NPZ files and links them
back to generator runs by reading ``results/runs/*/status.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.artifacts import utc_now


FIELDNAMES = [
    "dataset_id",
    "path",
    "distance",
    "p",
    "rounds",
    "num_shots",
    "num_detectors",
    "num_observables",
    "circuit_hash",
    "created_at",
    "generator_run_id",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _scalar(data: np.lib.npyio.NpzFile, key: str, default: Any = "") -> Any:
    if key not in data:
        return default
    value = data[key]
    return value.item() if getattr(value, "shape", None) == () else value


def read_npz_manifest_row(path: Path, *, root: Path, created_at: str) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
        distance = int(_scalar(data, "distance"))
        p = float(_scalar(data, "p"))
        rounds = int(_scalar(data, "rounds"))
        num_shots = int(data["detectors"].shape[0])
        circuit_hash = str(_scalar(data, "circuit_hash", ""))
        row = {
            "path": rel_path,
            "distance": distance,
            "p": p,
            "rounds": rounds,
            "num_shots": num_shots,
            "num_detectors": int(data["detectors"].shape[1]),
            "num_observables": int(data["observables"].shape[1] if data["observables"].ndim == 2 else 1),
            "circuit_hash": circuit_hash,
            "created_at": created_at,
            "generator_run_id": "",
        }
    row["dataset_id"] = f"d{distance}_p{p}_r{rounds}_n{num_shots}_{circuit_hash}"
    return row


def _path_keys(path: str | Path, *, root: Path) -> set[str]:
    path_obj = Path(path)
    keys = {path_obj.as_posix(), str(path)}
    try:
        keys.add(path_obj.resolve().relative_to(root.resolve()).as_posix())
    except (OSError, ValueError):
        pass
    if not path_obj.is_absolute():
        keys.add((root / path_obj).as_posix())
    return keys


def generator_run_lookup(runs_dir: Path, *, root: Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for status_path in sorted(runs_dir.glob("*/status.json")):
        try:
            status = json.loads(status_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        run_id = str(status.get("run_id", status_path.parent.name))
        for data_path in status.get("data_paths", []):
            for key in _path_keys(data_path, root=root):
                lookup[key] = run_id
    return lookup


def build_manifest_rows(data_dir: Path, runs_dir: Path, *, root: Path) -> list[dict[str, Any]]:
    created_at = utc_now()
    generator_lookup = generator_run_lookup(runs_dir, root=root)
    rows = []
    for npz_path in sorted(data_dir.rglob("*.npz")):
        row = read_npz_manifest_row(npz_path, root=root, created_at=created_at)
        for key in _path_keys(row["path"], root=root) | _path_keys(npz_path, root=root):
            if key in generator_lookup:
                row["generator_run_id"] = generator_lookup[key]
                break
        rows.append(row)
    return rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDNAMES})


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    rows = build_manifest_rows(args.data_dir, args.runs_dir, root=root)
    if args.dry_run:
        print(f"Would write {len(rows)} dataset rows to {args.manifest}")
        return
    write_manifest(args.manifest, rows)
    print(f"Wrote {len(rows)} dataset rows to {args.manifest}")


if __name__ == "__main__":
    main()
