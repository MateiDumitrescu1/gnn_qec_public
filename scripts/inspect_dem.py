#!/usr/bin/env python
"""Inspect Stim detector error model parsing for DEM-informed graphs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_utils import build_surface_code_circuit
from src.data.graph_builder import build_dem_graph, iter_dem_error_groups


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="z")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--include-radius", action="store_true")
    parser.add_argument("--radius", type=float, default=0.6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    circuit = build_surface_code_circuit(
        distance=args.distance,
        rounds=args.rounds,
        p=args.p,
        basis=args.basis,
    )
    dem = circuit.detector_error_model(decompose_errors=True)

    print(
        f"circuit: distance={args.distance} rounds={args.rounds} "
        f"basis={args.basis} p={args.p}"
    )
    print(f"num_detectors: {circuit.num_detectors}")
    print(f"num_observables: {circuit.num_observables}")
    print()
    print(f"first {args.limit} DEM instructions:")
    for idx, instruction in zip(range(args.limit), dem):
        print(f"{idx:04d}: {instruction.type}: {instruction}")
    print()

    groups, parse_stats = iter_dem_error_groups(dem)
    print("parsed DEM stats:")
    for key in sorted(parse_stats):
        print(f"  {key}: {parse_stats[key]}")
    print()
    print(f"first {args.limit} parsed error groups:")
    for idx, group in enumerate(groups[: args.limit]):
        print(
            f"{idx:04d}: p={group.probability:.8g} "
            f"detectors={list(group.detectors)} logicals={list(group.logicals)}"
        )
    print()

    graph = build_dem_graph(
        circuit,
        include_radius=args.include_radius,
        radius=args.radius,
        print_stats=False,
    )
    print("graph stats:")
    for key in sorted(graph.stats):
        print(f"  {key}: {graph.stats[key]}")


if __name__ == "__main__":
    main()
