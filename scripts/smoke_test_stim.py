#!/usr/bin/env python
"""Minimal Stim/PyMatching smoke test."""

from __future__ import annotations

import sys
from pathlib import Path

import pymatching

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_utils import build_surface_code_circuit, sample_detector_data
from src.eval.metrics import logical_failure_probability, logical_fidelity


def main() -> None:
    distance = 3
    rounds = 9
    p = 0.001
    shots = 1000

    circuit = build_surface_code_circuit(distance=distance, rounds=rounds, p=p, basis="z")
    dets, obs = sample_detector_data(circuit, shots, seed=1234)
    print(f"detector shape: {dets.shape}")
    print(f"observable shape: {obs.shape}")

    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    pred = matching.decode_batch(dets)
    p_l = logical_failure_probability(pred, obs)
    print(f"p_L: {p_l:.6g}")
    print(f"F_L: {logical_fidelity(p_l):.6g}")


if __name__ == "__main__":
    main()
