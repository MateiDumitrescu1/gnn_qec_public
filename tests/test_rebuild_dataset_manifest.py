import csv
import json

import numpy as np

from scripts.rebuild_dataset_manifest import build_manifest_rows, write_manifest


def test_rebuild_manifest_links_npz_to_generator_run(tmp_path):
    dataset_path = tmp_path / "data" / "processed" / "tiny" / "d3_p0.001_r1_n4.npz"
    dataset_path.parent.mkdir(parents=True)
    np.savez_compressed(
        dataset_path,
        detectors=np.zeros((4, 8), dtype=np.uint8),
        observables=np.zeros((4, 1), dtype=np.uint8),
        distance=np.asarray(3),
        rounds=np.asarray(1),
        p=np.asarray(0.001),
        basis=np.asarray("z"),
        circuit_hash=np.asarray("abc123"),
        circuit_text=np.asarray(""),
    )
    run_dir = tmp_path / "results" / "runs" / "generate_run"
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text(
        json.dumps(
            {
                "run_id": "generate_run",
                "data_paths": ["data/processed/tiny/d3_p0.001_r1_n4.npz"],
            }
        )
    )

    rows = build_manifest_rows(
        tmp_path / "data" / "processed",
        tmp_path / "results" / "runs",
        root=tmp_path,
    )

    assert len(rows) == 1
    assert rows[0]["path"] == "data/processed/tiny/d3_p0.001_r1_n4.npz"
    assert rows[0]["generator_run_id"] == "generate_run"
    assert rows[0]["dataset_id"] == "d3_p0.001_r1_n4_abc123"

    manifest_path = tmp_path / "data" / "processed" / "manifest.csv"
    write_manifest(manifest_path, rows)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))

    assert written[0]["generator_run_id"] == "generate_run"
