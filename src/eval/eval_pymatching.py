"""Evaluate PyMatching on fresh Stim samples."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pymatching
from tqdm import tqdm

from src.data.data_utils import build_surface_code_circuit, sample_detector_data
from src.eval.metrics import logical_failure_probability, logical_fidelity
from src.utils.artifacts import append_csv_row, managed_run
from src.utils.seed import seed_everything


FIELDNAMES = [
    "run_id",
    "model",
    "distance",
    "p",
    "rounds",
    "num_eval_shots",
    "p_L",
    "F_L",
    "wall_time_seconds",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="z")
    parser.add_argument("--rounds", type=int, nargs="+", required=True)
    parser.add_argument("--shots", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--aggregate", type=Path, default=Path("results/aggregate/pymatching_d3_p0.001.csv"))
    return parser.parse_args()


def decode_batch(circuit, dets: np.ndarray) -> np.ndarray:
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    pred = matching.decode_batch(dets)
    return np.asarray(pred)


def main() -> None:
    args = parse_args()
    config = vars(args).copy()
    config["aggregate"] = str(config["aggregate"])
    seed_everything(args.seed)
    with managed_run(
        stage="eval",
        model="pymatching",
        config=config,
        distance=args.distance,
        scale=f"{args.shots}shots",
    ) as run:
        run_eval = run.root / "eval.csv"
        for round_count in tqdm(args.rounds, desc="PyMatching eval"):
            circuit = build_surface_code_circuit(args.distance, round_count, args.p, args.basis)
            dets, obs = sample_detector_data(circuit, args.shots, seed=args.seed + round_count)
            start = time.perf_counter()
            pred = decode_batch(circuit, dets)
            wall_time = time.perf_counter() - start
            p_l = logical_failure_probability(pred, obs)
            row = {
                "run_id": run.run_id,
                "model": "pymatching",
                "distance": args.distance,
                "p": args.p,
                "rounds": round_count,
                "num_eval_shots": args.shots,
                "p_L": p_l,
                "F_L": logical_fidelity(p_l),
                "wall_time_seconds": wall_time,
            }
            append_csv_row(run_eval, row, FIELDNAMES)
            append_csv_row(args.aggregate, row, FIELDNAMES)
            run.append_metric(**row)
        run.write_status("completed", eval_path=str(run_eval), aggregate_path=str(args.aggregate))


if __name__ == "__main__":
    main()
