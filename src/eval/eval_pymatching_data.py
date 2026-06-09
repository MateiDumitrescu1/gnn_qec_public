"""Evaluate PyMatching on existing generated detector datasets."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pymatching
from tqdm import tqdm

from src.data.data_utils import build_surface_code_circuit
from src.eval.metrics import logical_failure_probability, logical_fidelity
from src.utils.artifacts import append_csv_row, managed_run


FIELDNAMES = [
    "run_id",
    "model",
    "dataset_path",
    "distance",
    "p",
    "basis",
    "rounds",
    "num_shots",
    "label_positive_rate",
    "pred_positive_rate",
    "p_L",
    "F_L",
    "wall_time_seconds",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path, default=Path("results/aggregate/pymatching_data.csv"))
    return parser.parse_args()


def load_scalar(data: np.lib.npyio.NpzFile, key: str):
    value = data[key]
    if value.shape == ():
        return value.item()
    return value


def main() -> None:
    args = parse_args()
    paths = sorted(args.data_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in {args.data_dir}")

    config = {"data_dir": str(args.data_dir), "aggregate": str(args.aggregate)}
    with managed_run("eval", "pymatching_data", config=config, scale=args.data_dir.name) as run:
        run_eval = run.root / "eval.csv"
        for path in tqdm(paths, desc=f"PyMatching {args.data_dir.name}"):
            with np.load(path, allow_pickle=False) as data:
                dets = data["detectors"]
                obs = data["observables"]
                distance = int(load_scalar(data, "distance"))
                rounds = int(load_scalar(data, "rounds"))
                p = float(load_scalar(data, "p"))
                basis = str(load_scalar(data, "basis"))

            circuit = build_surface_code_circuit(distance=distance, rounds=rounds, p=p, basis=basis)
            dem = circuit.detector_error_model(decompose_errors=True)
            matching = pymatching.Matching.from_detector_error_model(dem)
            start = time.perf_counter()
            pred = np.asarray(matching.decode_batch(dets))
            wall_time = time.perf_counter() - start

            y = obs[:, 0] if obs.ndim == 2 else obs
            pred0 = pred[:, 0] if pred.ndim == 2 else pred
            p_l = logical_failure_probability(pred0, y)
            row = {
                "run_id": run.run_id,
                "model": "pymatching",
                "dataset_path": str(path),
                "distance": distance,
                "p": p,
                "basis": basis,
                "rounds": rounds,
                "num_shots": int(dets.shape[0]),
                "label_positive_rate": float(np.mean(y)),
                "pred_positive_rate": float(np.mean(pred0)),
                "p_L": p_l,
                "F_L": logical_fidelity(p_l),
                "wall_time_seconds": wall_time,
            }
            append_csv_row(run_eval, row, FIELDNAMES)
            append_csv_row(args.aggregate, row, FIELDNAMES)
            run.append_metric(**row)


if __name__ == "__main__":
    main()
