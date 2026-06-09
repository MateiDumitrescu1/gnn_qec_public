#!/usr/bin/env python
"""Visualize a real subgraph from the radius, DEM, and DEM+radius builders."""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_utils import build_surface_code_circuit
from src.data.graph_builder import EDGE_FEATURE_NAMES, DetectorGraph, build_dem_graph, build_detector_graph


@dataclass(frozen=True)
class EdgeRecord:
    src: int
    dst: int
    attrs: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="z")
    parser.add_argument("--radius", type=float, default=0.6)
    parser.add_argument("--max-detectors", type=int, default=10)
    parser.add_argument("--figure-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--graph-dir", type=Path, default=Path("results/gnn_graphs"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Deprecated alias for --figure-dir.")
    parser.add_argument("--basename", type=str, default="actual_radius_dem_subgraph")
    return parser.parse_args()


def feature_index(name: str) -> int:
    return list(EDGE_FEATURE_NAMES).index(name)


def edge_records(graph: DetectorGraph) -> dict[tuple[int, int], EdgeRecord]:
    """Return one canonical record per undirected non-self edge.

    The graph stores both directed edges. For visualization we collapse them to
    one row, merging categorical flags while keeping one direction's deltas.
    """
    edge_index = graph.edge_index.cpu().numpy()
    edge_attr = graph.edge_attr.cpu().numpy()
    records: dict[tuple[int, int], EdgeRecord] = {}
    for col in range(edge_index.shape[1]):
        src = int(edge_index[0, col])
        dst = int(edge_index[1, col])
        if src == dst:
            continue
        key = (src, dst) if src < dst else (dst, src)
        attrs = {name: float(edge_attr[col, i]) for i, name in enumerate(EDGE_FEATURE_NAMES)}
        if key not in records:
            records[key] = EdgeRecord(src=key[0], dst=key[1], attrs=attrs)
        else:
            merged = dict(records[key].attrs)
            for name in (
                "is_dem_edge",
                "is_radius_edge",
                "is_boundary_edge",
                "is_logical_boundary_edge",
                "causes_observable",
            ):
                merged[name] = max(merged[name], attrs[name])
            merged["probability"] = max(merged["probability"], attrs["probability"])
            merged["dem_weight_norm"] = max(merged["dem_weight_norm"], attrs["dem_weight_norm"])
            merged["num_detectors_in_error_norm"] = max(
                merged["num_detectors_in_error_norm"],
                attrs["num_detectors_in_error_norm"],
            )
            merged["num_mechanisms_norm"] = max(merged["num_mechanisms_norm"], attrs["num_mechanisms_norm"])
            records[key] = EdgeRecord(src=key[0], dst=key[1], attrs=merged)
    return records


def detector_projection(coords: np.ndarray) -> np.ndarray:
    """Project Stim detector coordinates to a compact x/time plotting plane."""
    if coords.shape[1] < 3:
        out = np.zeros((coords.shape[0], 2), dtype=np.float32)
        out[:, 0] = np.arange(coords.shape[0], dtype=np.float32)
        return out
    out = np.zeros((coords.shape[0], 2), dtype=np.float32)
    # Stim coordinates are spatial x/y plus time. Tilt y into x so detectors
    # with the same x and t but different y do not collapse in the drawing.
    out[:, 0] = coords[:, 0] + 0.35 * coords[:, 1]
    out[:, 1] = coords[:, 2]
    return out


def centrality_score(pair: tuple[int, int], positions: np.ndarray) -> float:
    center = np.median(positions, axis=0)
    midpoint = (positions[pair[0]] + positions[pair[1]]) / 2.0
    return float(np.linalg.norm(midpoint - center))


def choose_detector_subset(
    plus_graph: DetectorGraph,
    plus_edges: dict[tuple[int, int], EdgeRecord],
    max_detectors: int,
) -> set[int]:
    num_detectors = int(plus_graph.detector_mask.sum().item())
    positions = detector_projection(plus_graph.coords[:num_detectors])
    detector_edges = {
        key: rec
        for key, rec in plus_edges.items()
        if key[0] < num_detectors and key[1] < num_detectors
    }
    overlap_edges = [
        key
        for key, rec in detector_edges.items()
        if rec.attrs["is_dem_edge"] > 0.5 and rec.attrs["is_radius_edge"] > 0.5
    ]
    seed_edges = overlap_edges or list(detector_edges)
    if not seed_edges:
        center = np.median(positions, axis=0)
        order = np.argsort(np.linalg.norm(positions - center, axis=1))
        return set(int(i) for i in order[:max_detectors])

    seed = min(seed_edges, key=lambda key: centrality_score(key, positions))
    selected = set(seed)
    while len(selected) < max_detectors:
        candidates = []
        for key, rec in detector_edges.items():
            if key[0] in selected or key[1] in selected:
                new_nodes = [node for node in key if node not in selected]
                if not new_nodes:
                    continue
                overlap_bonus = 2.0 if rec.attrs["is_dem_edge"] > 0.5 and rec.attrs["is_radius_edge"] > 0.5 else 0.0
                dem_bonus = 1.0 if rec.attrs["is_dem_edge"] > 0.5 else 0.0
                radius_bonus = 0.5 if rec.attrs["is_radius_edge"] > 0.5 else 0.0
                score = centrality_score(key, positions) - overlap_bonus - dem_bonus - radius_bonus
                candidates.append((score, new_nodes))
        if not candidates:
            break
        _, nodes = min(candidates, key=lambda item: item[0])
        for node in nodes:
            selected.add(node)
            if len(selected) >= max_detectors:
                break
    return selected


def boundary_nodes_for_subset(
    graph: DetectorGraph,
    edges: dict[tuple[int, int], EdgeRecord],
    selected_detectors: set[int],
) -> set[int]:
    num_detectors = int(graph.detector_mask.sum().item())
    out: set[int] = set()
    for src, dst in edges:
        if src in selected_detectors and dst >= num_detectors:
            out.add(dst)
        if dst in selected_detectors and src >= num_detectors:
            out.add(src)
    return out


def node_label(node: int, num_detectors: int) -> str:
    if node < num_detectors:
        return f"D{node}"
    if node == num_detectors:
        return "generic_boundary"
    if node == num_detectors + 1:
        return "logical_boundary_L0"
    return f"B{node - num_detectors}"


def make_positions(graph: DetectorGraph, nodes: Iterable[int]) -> dict[int, tuple[float, float]]:
    num_detectors = int(graph.detector_mask.sum().item())
    positions_2d = detector_projection(graph.coords[:num_detectors])
    selected_detectors = sorted(node for node in nodes if node < num_detectors)
    x_values = [float(positions_2d[node, 0]) for node in selected_detectors] or [0.0]
    y_values = [float(positions_2d[node, 1]) for node in selected_detectors] or [0.0]
    x_max = max(x_values)
    y_min = min(y_values)
    y_max = max(y_values)
    y_mid = (y_min + y_max) / 2.0
    positions: dict[int, tuple[float, float]] = {
        node: (float(positions_2d[node, 0]), float(positions_2d[node, 1]))
        for node in selected_detectors
    }
    for idx, node in enumerate(sorted(node for node in nodes if node >= num_detectors)):
        positions[node] = (x_max + 2.0, y_mid + (idx - 0.5) * 1.2)
    return positions


def selected_edges(
    edges: dict[tuple[int, int], EdgeRecord],
    nodes: set[int],
) -> list[EdgeRecord]:
    return [rec for key, rec in sorted(edges.items()) if key[0] in nodes and key[1] in nodes]


def panel_transform(
    positions: dict[int, tuple[float, float]],
    *,
    origin_x: float,
    origin_y: float,
    width: float,
    height: float,
) -> dict[int, tuple[float, float]]:
    xs = [pos[0] for pos in positions.values()] or [0.0]
    ys = [pos[1] for pos in positions.values()] or [0.0]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - y_min, 1.0)
    pad = 42.0
    out: dict[int, tuple[float, float]] = {}
    for node, (x, y) in positions.items():
        sx = origin_x + pad + ((x - x_min) / x_span) * (width - 2.0 * pad)
        # SVG y grows downward; invert so detector time increases upward.
        sy = origin_y + height - pad - ((y - y_min) / y_span) * (height - 2.0 * pad)
        out[node] = (sx, sy)
    return out


def svg_line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str,
    width: float,
    dash: bool = False,
    opacity: float = 1.0,
) -> str:
    dash_attr = ' stroke-dasharray="7 5"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" opacity="{opacity:.2f}"'
        f'{dash_attr} stroke-linecap="round" />'
    )


def dem_visual_style(probability: float, max_probability: float) -> tuple[float, float]:
    if probability <= 0.0 or max_probability <= 0.0:
        return 1.3, 0.55
    scaled = float(np.sqrt(probability / max_probability))
    return 1.0 + 3.0 * scaled, 0.35 + 0.60 * scaled


def draw_edges_svg(
    positions: dict[int, tuple[float, float]],
    edges: list[EdgeRecord],
    panel: str,
    max_dem_probability: float,
) -> list[str]:
    elements: list[str] = []
    for rec in edges:
        x1, y1 = positions[rec.src]
        x2, y2 = positions[rec.dst]
        is_dem = rec.attrs["is_dem_edge"] > 0.5
        is_radius = rec.attrs["is_radius_edge"] > 0.5
        dem_width, dem_opacity = dem_visual_style(rec.attrs["probability"], max_dem_probability)
        if panel == "dem_plus_radius" and is_dem and is_radius:
            elements.append(svg_line(x1, y1, x2, y2, color="#1f77b4", width=2.1, dash=True, opacity=0.75))
            elements.append(svg_line(x1, y1, x2, y2, color="#d62728", width=dem_width, opacity=dem_opacity))
        elif is_dem:
            elements.append(svg_line(x1, y1, x2, y2, color="#d62728", width=dem_width, opacity=dem_opacity))
        elif is_radius:
            elements.append(svg_line(x1, y1, x2, y2, color="#1f77b4", width=1.8, dash=True, opacity=0.75))
    return elements


def draw_nodes_svg(graph: DetectorGraph, positions: dict[int, tuple[float, float]]) -> list[str]:
    num_detectors = int(graph.detector_mask.sum().item())
    elements: list[str] = []
    for node, (x, y) in positions.items():
        if node < num_detectors:
            elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7.2" fill="white" stroke="black" stroke-width="1.4" />')
            elements.append(
                f'<text x="{x:.2f}" y="{y + 18.0:.2f}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="9">D{node}</text>'
            )
        else:
            label = html.escape(node_label(node, num_detectors))
            if node == num_detectors:
                elements.append(
                    f'<rect x="{x - 8.5:.2f}" y="{y - 8.5:.2f}" width="17" height="17" '
                    f'fill="#d9d9d9" stroke="black" stroke-width="1.4" />'
                )
            else:
                points = f"{x:.2f},{y - 10.0:.2f} {x + 10.0:.2f},{y:.2f} {x:.2f},{y + 10.0:.2f} {x - 10.0:.2f},{y:.2f}"
                elements.append(f'<polygon points="{points}" fill="#d9d9d9" stroke="black" stroke-width="1.4" />')
            elements.append(
                f'<text x="{x:.2f}" y="{y + 24.0:.2f}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="8">{label}</text>'
            )
    return elements


def draw_panel_svg(
    title: str,
    graph: DetectorGraph,
    edges: dict[tuple[int, int], EdgeRecord],
    selected_detectors: set[int],
    panel: str,
    *,
    origin_x: float,
    origin_y: float,
    width: float,
    height: float,
    max_dem_probability: float,
) -> tuple[list[EdgeRecord], list[str]]:
    edge_list, positions = prepare_panel(graph, edges, selected_detectors, panel)
    svg_positions = panel_transform(positions, origin_x=origin_x, origin_y=origin_y, width=width, height=height)
    elements = [
        f'<rect x="{origin_x:.2f}" y="{origin_y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="white" stroke="#cccccc" />',
        f'<text x="{origin_x + width / 2.0:.2f}" y="{origin_y + 24.0:.2f}" text-anchor="middle" '
        f'font-family="Arial, sans-serif" font-size="16" font-weight="bold">{html.escape(title)}</text>',
        f'<text x="{origin_x + 18.0:.2f}" y="{origin_y + 50.0:.2f}" '
        f'font-family="Arial, sans-serif" font-size="11" fill="#555555">time ↑</text>',
    ]
    elements.extend(draw_edges_svg(svg_positions, edge_list, panel, max_dem_probability))
    elements.extend(draw_nodes_svg(graph, svg_positions))
    return edge_list, elements


def prepare_panel(
    graph: DetectorGraph,
    edges: dict[tuple[int, int], EdgeRecord],
    selected_detectors: set[int],
    panel: str,
) -> tuple[list[EdgeRecord], dict[int, tuple[float, float]]]:
    nodes = set(selected_detectors)
    if panel != "radius":
        nodes |= boundary_nodes_for_subset(graph, edges, selected_detectors)
    positions = make_positions(graph, nodes)
    return selected_edges(edges, nodes), positions


def write_svg(path: Path, width: int, height: int, elements: list[str]) -> None:
    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white" />',
            *elements,
            "</svg>",
        ]
    )
    path.write_text(svg)


def write_edges_csv(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    fieldnames = [
        "variant",
        "src",
        "dst",
        "src_label",
        "dst_label",
        "src_coord",
        "dst_coord",
        *EDGE_FEATURE_NAMES,
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    figure_dir = args.out_dir if args.out_dir is not None else args.figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    args.graph_dir.mkdir(parents=True, exist_ok=True)
    circuit = build_surface_code_circuit(args.distance, args.rounds, args.p, args.basis)
    radius_graph = build_detector_graph(circuit, radius=args.radius, add_self_loops=True, print_stats=False)
    dem_graph = build_dem_graph(circuit, include_radius=False, radius=args.radius, add_self_loops=True, print_stats=False)
    plus_graph = build_dem_graph(circuit, include_radius=True, radius=args.radius, add_self_loops=True, print_stats=False)

    radius_edges = edge_records(radius_graph)
    dem_edges = edge_records(dem_graph)
    plus_edges = edge_records(plus_graph)
    selected_detectors = choose_detector_subset(plus_graph, plus_edges, args.max_detectors)
    panel_specs = [
        ("radius", "(a) Radius graph", radius_graph, radius_edges, panel_xs[0] if "panel_xs" in locals() else 25),
        ("dem", "(b) DEM graph", dem_graph, dem_edges, panel_xs[1] if "panel_xs" in locals() else 460),
        ("dem_plus_radius", "(c) DEM + radius graph", plus_graph, plus_edges, panel_xs[2] if "panel_xs" in locals() else 895),
    ]
    prepared = {
        variant: prepare_panel(graph, edges, selected_detectors, variant)[0]
        for variant, _, graph, edges, _ in panel_specs
    }
    max_dem_probability = max(
        (
            rec.attrs["probability"]
            for records in prepared.values()
            for rec in records
            if rec.attrs["is_dem_edge"] > 0.5
        ),
        default=0.0,
    )

    canvas_width = 1320
    canvas_height = 520
    panel_width = 400
    panel_height = 360
    panel_y = 80
    panel_xs = [25, 460, 895]
    panel_specs = [
        ("radius", "(a) Radius graph", radius_graph, radius_edges, panel_xs[0]),
        ("dem", "(b) DEM graph", dem_graph, dem_edges, panel_xs[1]),
        ("dem_plus_radius", "(c) DEM + radius graph", plus_graph, plus_edges, panel_xs[2]),
    ]
    svg_elements = [
        f'<text x="{canvas_width / 2:.2f}" y="34" text-anchor="middle" '
        f'font-family="Arial, sans-serif" font-size="20" font-weight="bold">'
        f'Actual graph-builder subgraph: d={args.distance}, r={args.rounds}, p={args.p}, radius={args.radius}</text>',
        f'<text x="{canvas_width / 2:.2f}" y="56" text-anchor="middle" '
        f'font-family="Arial, sans-serif" font-size="12" fill="#555555">'
        f'Real Stim detector graph subset; directed duplicate edges and self-loops are omitted for clarity.</text>',
    ]
    drawn: dict[str, list[EdgeRecord]] = {}
    for variant, title, graph, edges, panel_x in panel_specs:
        records, elements = draw_panel_svg(
            title,
            graph,
            edges,
            selected_detectors,
            variant,
            origin_x=panel_x,
            origin_y=panel_y,
            width=panel_width,
            height=panel_height,
            max_dem_probability=max_dem_probability,
        )
        drawn[variant] = records
        svg_elements.extend(elements)

    legend_y = 480
    svg_elements.extend(
        [
            svg_line(210, legend_y, 250, legend_y, color="#d62728", width=1.1, opacity=0.45),
            svg_line(270, legend_y, 310, legend_y, color="#d62728", width=4.0, opacity=0.95),
            '<text x="322" y="484" font-family="Arial, sans-serif" font-size="12">DEM edge: width/opacity ∝ sqrt(probability)</text>',
            svg_line(590, legend_y, 640, legend_y, color="#1f77b4", width=1.8, dash=True, opacity=0.75),
            '<text x="650" y="484" font-family="Arial, sans-serif" font-size="12">radius edge</text>',
            svg_line(765, legend_y, 815, legend_y, color="#1f77b4", width=1.8, dash=True, opacity=0.75),
            svg_line(765, legend_y, 815, legend_y, color="#d62728", width=3.2, opacity=0.9),
            '<text x="825" y="484" font-family="Arial, sans-serif" font-size="12">overlap: both flags set</text>',
            '<rect x="1015" y="471" width="16" height="16" fill="#d9d9d9" stroke="black" stroke-width="1.3" />',
            '<text x="1041" y="484" font-family="Arial, sans-serif" font-size="12">boundary node</text>',
        ]
    )

    svg_path = figure_dir / f"{args.basename}.svg"
    write_svg(svg_path, canvas_width, canvas_height, svg_elements)

    edge_rows: list[dict[str, object]] = []
    graph_by_variant = {"radius": radius_graph, "dem": dem_graph, "dem_plus_radius": plus_graph}
    for variant, records in drawn.items():
        graph = graph_by_variant[variant]
        num_detectors = int(graph.detector_mask.sum().item())
        for rec in records:
            row = {
                "variant": variant,
                "src": rec.src,
                "dst": rec.dst,
                "src_label": node_label(rec.src, num_detectors),
                "dst_label": node_label(rec.dst, num_detectors),
                "src_coord": graph.coords[rec.src].tolist(),
                "dst_coord": graph.coords[rec.dst].tolist(),
            }
            row.update({name: rec.attrs[name] for name in EDGE_FEATURE_NAMES})
            edge_rows.append(row)

    csv_path = args.graph_dir / f"{args.basename}_edges.csv"
    json_path = args.graph_dir / f"{args.basename}_metadata.json"
    write_edges_csv(csv_path, edge_rows)
    metadata = {
        "circuit": {
            "distance": args.distance,
            "rounds": args.rounds,
            "p": args.p,
            "basis": args.basis,
            "num_detectors": circuit.num_detectors,
            "num_observables": circuit.num_observables,
        },
        "selected_detectors": sorted(selected_detectors),
        "dem_visual_encoding": {
            "edge_width": "1.0 + 3.0 * sqrt(edge_probability / max_drawn_dem_probability)",
            "edge_opacity": "0.35 + 0.60 * sqrt(edge_probability / max_drawn_dem_probability)",
            "max_drawn_dem_probability": max_dem_probability,
        },
        "graph_stats": {
            "radius": radius_graph.stats,
            "dem": dem_graph.stats,
            "dem_plus_radius": plus_graph.stats,
        },
        "outputs": {
            "svg": str(svg_path),
            "edges_csv": str(csv_path),
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    print(f"Wrote {svg_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Selected detectors: {sorted(selected_detectors)}")
    print(f"Recorded edges: {len(edge_rows)}")


if __name__ == "__main__":
    main()
