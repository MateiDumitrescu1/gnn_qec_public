#!/usr/bin/env python
"""Visualize active-defect pooling on a real sampled detector graph."""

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

from src.data.data_utils import build_surface_code_circuit, sample_detector_data
from src.data.graph_builder import EDGE_FEATURE_NAMES, DetectorGraph, build_dem_graph


@dataclass(frozen=True)
class EdgeRecord:
    src: int
    dst: int
    is_dem: bool
    is_radius: bool
    is_boundary: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="z")
    parser.add_argument("--radius", type=float, default=0.6)
    parser.add_argument("--shots", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-active", type=int, default=5)
    parser.add_argument("--max-detectors", type=int, default=14)
    parser.add_argument("--figure-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--graph-dir", type=Path, default=Path("results/gnn_graphs"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Deprecated alias for --figure-dir.")
    parser.add_argument("--basename", type=str, default="actual_active_pooling")
    return parser.parse_args()


def feature_index(name: str) -> int:
    return list(EDGE_FEATURE_NAMES).index(name)


def edge_records(graph: DetectorGraph) -> dict[tuple[int, int], EdgeRecord]:
    edge_index = graph.edge_index.cpu().numpy()
    edge_attr = graph.edge_attr.cpu().numpy()
    is_dem_idx = feature_index("is_dem_edge")
    is_radius_idx = feature_index("is_radius_edge")
    is_boundary_idx = feature_index("is_boundary_edge")
    records: dict[tuple[int, int], EdgeRecord] = {}
    for col in range(edge_index.shape[1]):
        src = int(edge_index[0, col])
        dst = int(edge_index[1, col])
        if src == dst:
            continue
        key = (src, dst) if src < dst else (dst, src)
        rec = EdgeRecord(
            src=key[0],
            dst=key[1],
            is_dem=bool(edge_attr[col, is_dem_idx] > 0.5),
            is_radius=bool(edge_attr[col, is_radius_idx] > 0.5),
            is_boundary=bool(edge_attr[col, is_boundary_idx] > 0.5),
        )
        if key in records:
            old = records[key]
            rec = EdgeRecord(
                src=key[0],
                dst=key[1],
                is_dem=old.is_dem or rec.is_dem,
                is_radius=old.is_radius or rec.is_radius,
                is_boundary=old.is_boundary or rec.is_boundary,
            )
        records[key] = rec
    return records


def detector_projection(coords: np.ndarray) -> np.ndarray:
    out = np.zeros((coords.shape[0], 2), dtype=np.float32)
    out[:, 0] = coords[:, 0] + 0.35 * coords[:, 1]
    out[:, 1] = coords[:, 2]
    return out


def choose_shot(detectors: np.ndarray, target_active: int) -> int:
    active_counts = detectors.sum(axis=1)
    candidates = np.flatnonzero(active_counts >= 2)
    if candidates.size == 0:
        return int(np.argmax(active_counts))
    scores = np.abs(active_counts[candidates] - target_active)
    return int(candidates[int(np.argmin(scores))])


def choose_detector_subset(
    graph: DetectorGraph,
    edges: dict[tuple[int, int], EdgeRecord],
    detector_bits: np.ndarray,
    max_detectors: int,
) -> set[int]:
    num_detectors = int(graph.detector_mask.sum().item())
    active = set(int(i) for i in np.flatnonzero(detector_bits[:num_detectors]))
    if len(active) >= max_detectors:
        positions = detector_projection(graph.coords[:num_detectors])
        center = np.median(positions[list(active)], axis=0)
        ordered = sorted(active, key=lambda node: float(np.linalg.norm(positions[node] - center)))
        return set(ordered[:max_detectors])

    selected = set(active)
    detector_edges = [edge for edge in edges.values() if edge.src < num_detectors and edge.dst < num_detectors]
    while len(selected) < max_detectors:
        candidates: list[tuple[float, int]] = []
        for edge in detector_edges:
            if edge.src in selected and edge.dst not in selected:
                bonus = 0.0 if edge.is_radius else 0.5
                candidates.append((bonus, edge.dst))
            if edge.dst in selected and edge.src not in selected:
                bonus = 0.0 if edge.is_radius else 0.5
                candidates.append((bonus, edge.src))
        if not candidates:
            break
        _, node = min(candidates, key=lambda item: item[0])
        selected.add(int(node))
    if len(selected) < max_detectors:
        positions = detector_projection(graph.coords[:num_detectors])
        center = np.median(positions[list(selected)] if selected else positions, axis=0)
        for node in np.argsort(np.linalg.norm(positions - center, axis=1)):
            selected.add(int(node))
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
    for edge in edges.values():
        if edge.src in selected_detectors and edge.dst >= num_detectors:
            out.add(edge.dst)
        if edge.dst in selected_detectors and edge.src >= num_detectors:
            out.add(edge.src)
    return out


def node_label(node: int, num_detectors: int) -> str:
    if node < num_detectors:
        return f"D{node}"
    if node == num_detectors:
        return "generic boundary"
    if node == num_detectors + 1:
        return "logical boundary"
    return f"B{node - num_detectors}"


def raw_positions(graph: DetectorGraph, nodes: Iterable[int]) -> dict[int, tuple[float, float]]:
    num_detectors = int(graph.detector_mask.sum().item())
    positions_2d = detector_projection(graph.coords[:num_detectors])
    detectors = sorted(node for node in nodes if node < num_detectors)
    x_values = [float(positions_2d[node, 0]) for node in detectors] or [0.0]
    y_values = [float(positions_2d[node, 1]) for node in detectors] or [0.0]
    x_max = max(x_values)
    y_mid = (min(y_values) + max(y_values)) / 2.0
    positions = {node: (float(positions_2d[node, 0]), float(positions_2d[node, 1])) for node in detectors}
    for idx, node in enumerate(sorted(node for node in nodes if node >= num_detectors)):
        positions[node] = (x_max + 2.0, y_mid + (idx - 0.5) * 1.2)
    return positions


def transform_positions(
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
    marker_end: bool = False,
) -> str:
    dash_attr = ' stroke-dasharray="6 5"' if dash else ""
    marker = ' marker-end="url(#arrow)"' if marker_end else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" opacity="{opacity:.2f}"'
        f'{dash_attr}{marker} stroke-linecap="round" />'
    )


def draw_graph_svg(
    graph: DetectorGraph,
    edges: dict[tuple[int, int], EdgeRecord],
    nodes: set[int],
    detector_bits: np.ndarray,
    *,
    origin_x: float,
    origin_y: float,
    width: float,
    height: float,
) -> tuple[list[str], dict[int, tuple[float, float]]]:
    num_detectors = int(graph.detector_mask.sum().item())
    positions = transform_positions(raw_positions(graph, nodes), origin_x=origin_x, origin_y=origin_y, width=width, height=height)
    elements = [
        f'<rect x="{origin_x}" y="{origin_y}" width="{width}" height="{height}" fill="white" stroke="#cccccc" />',
        f'<text x="{origin_x + width / 2:.2f}" y="{origin_y + 24:.2f}" text-anchor="middle" '
        f'font-family="Arial, sans-serif" font-size="16" font-weight="bold">Sampled detector graph</text>',
        f'<text x="{origin_x + 18:.2f}" y="{origin_y + 48:.2f}" font-family="Arial, sans-serif" font-size="11" fill="#555555">time ↑</text>',
    ]
    for edge in edges.values():
        if edge.src not in nodes or edge.dst not in nodes:
            continue
        x1, y1 = positions[edge.src]
        x2, y2 = positions[edge.dst]
        if edge.is_dem and edge.is_radius:
            elements.append(svg_line(x1, y1, x2, y2, color="#1f77b4", width=1.3, dash=True, opacity=0.35))
            elements.append(svg_line(x1, y1, x2, y2, color="#888888", width=1.1, opacity=0.45))
        elif edge.is_dem:
            elements.append(svg_line(x1, y1, x2, y2, color="#888888", width=1.1, opacity=0.45))
        elif edge.is_radius:
            elements.append(svg_line(x1, y1, x2, y2, color="#1f77b4", width=1.2, dash=True, opacity=0.30))

    for node, (x, y) in positions.items():
        if node < num_detectors:
            is_active = bool(detector_bits[node])
            is_final = bool(graph.final_node_mask[node].item())
            fill = "#ffb347" if is_active else "#d9d9d9"
            stroke = "#b45309" if is_active else "#666666"
            radius = 8.5 if is_active else 6.8
            stroke_width = 2.2 if is_active else 1.2
            elements.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.1f}" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="{stroke_width:.1f}" />'
            )
            if is_final:
                elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius + 3:.1f}" fill="none" stroke="#111111" stroke-width="1.1" />')
            elements.append(
                f'<text x="{x:.2f}" y="{y + 20:.2f}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="9">D{node}</text>'
            )
        else:
            label = html.escape(node_label(node, num_detectors))
            if node == num_detectors:
                elements.append(
                    f'<rect x="{x - 9:.2f}" y="{y - 9:.2f}" width="18" height="18" '
                    f'fill="#eeeeee" stroke="#333333" stroke-width="1.4" />'
                )
            else:
                points = f"{x:.2f},{y - 11:.2f} {x + 11:.2f},{y:.2f} {x:.2f},{y + 11:.2f} {x - 11:.2f},{y:.2f}"
                elements.append(f'<polygon points="{points}" fill="#eeeeee" stroke="#333333" stroke-width="1.4" />')
            elements.append(
                f'<text x="{x:.2f}" y="{y + 25:.2f}" text-anchor="middle" '
                f'font-family="Arial, sans-serif" font-size="8">{label}</text>'
            )
    return elements, positions


def svg_text_block(x: float, y: float, lines: list[str], *, size: int = 13, color: str = "#333333") -> list[str]:
    out: list[str] = []
    for idx, line in enumerate(lines):
        out.append(
            f'<text x="{x:.2f}" y="{y + idx * (size + 5):.2f}" '
            f'font-family="Arial, sans-serif" font-size="{size}" fill="{color}">{html.escape(line)}</text>'
        )
    return out


def draw_pooling_panels(
    *,
    origin_x: float,
    origin_y: float,
    width: float,
    active_count: int,
    selected_detector_count: int,
    total_detectors: int,
    active_final_count: int,
    final_count: int,
) -> list[str]:
    elements: list[str] = []
    all_y = origin_y
    active_y = origin_y + 205
    box_w = width
    box_h = 150
    for y, title in [(all_y, "Base all-node readout"), (active_y, "Added active-defect readout")]:
        elements.append(f'<rect x="{origin_x}" y="{y}" width="{box_w}" height="{box_h}" rx="10" fill="white" stroke="#cccccc" />')
        elements.append(
            f'<text x="{origin_x + 18}" y="{y + 28}" font-family="Arial, sans-serif" '
            f'font-size="16" font-weight="bold">{title}</text>'
        )

    # All-node pooling illustration.
    dot_start_x = origin_x + 34
    dot_y = all_y + 78
    for i in range(18):
        fill = "#ffb347" if i in {3, 8, 14} else "#d9d9d9"
        stroke = "#b45309" if fill == "#ffb347" else "#666666"
        elements.append(f'<circle cx="{dot_start_x + i * 18}" cy="{dot_y}" r="6" fill="{fill}" stroke="{stroke}" stroke-width="1" />')
    elements.append(svg_line(origin_x + 370, dot_y, origin_x + 450, dot_y, color="#555555", width=1.6, marker_end=True))
    elements.append(f'<rect x="{origin_x + 465}" y="{dot_y - 28}" width="170" height="56" rx="8" fill="#f7f7f7" stroke="#999999" />')
    elements.extend(
        svg_text_block(
            origin_x + 480,
            dot_y - 8,
            [
                "mean(all detectors)",
                "mean(final detectors)",
                "mean(boundaries)",
            ],
            size=11,
        )
    )
    elements.extend(
        svg_text_block(
            origin_x + 34,
            all_y + 118,
            [f"Signal from {active_count}/{total_detectors} fired detectors is mixed with many inactive embeddings."],
            size=12,
            color="#555555",
        )
    )

    # Active pooling illustration.
    active_dot_y = active_y + 78
    for i in range(max(active_count, 1)):
        elements.append(
            f'<circle cx="{dot_start_x + i * 34}" cy="{active_dot_y}" r="8" '
            f'fill="#ffb347" stroke="#b45309" stroke-width="2" />'
        )
    elements.append(svg_line(origin_x + 235, active_dot_y, origin_x + 450, active_dot_y, color="#b45309", width=1.8, marker_end=True))
    elements.append(f'<rect x="{origin_x + 465}" y="{active_dot_y - 40}" width="220" height="80" rx="8" fill="#fff7ed" stroke="#b45309" />')
    elements.extend(
        svg_text_block(
            origin_x + 480,
            active_dot_y - 18,
            [
                "mean(active detectors)",
                "sum(active detectors)",
                "mean/sum(active final)",
                "active fractions",
            ],
            size=11,
            color="#7c2d12",
        )
    )
    elements.extend(
        svg_text_block(
            origin_x + 34,
            active_y + 122,
            [f"Active final: {active_final_count}/{final_count}; selected view shows {selected_detector_count} detectors."],
            size=12,
            color="#555555",
        )
    )
    return elements


def write_svg(path: Path, width: int, height: int, elements: list[str]) -> None:
    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<defs>",
            '<marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">',
            '<path d="M 0 0 L 8 4 L 0 8 z" fill="#555555" />',
            "</marker>",
            "</defs>",
            '<rect width="100%" height="100%" fill="white" />',
            *elements,
            "</svg>",
        ]
    )
    path.write_text(svg)


def write_nodes_csv(path: Path, graph: DetectorGraph, nodes: set[int], detector_bits: np.ndarray) -> None:
    num_detectors = int(graph.detector_mask.sum().item())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "node",
                "label",
                "is_detector",
                "is_boundary",
                "is_final_detector",
                "detector_bit",
                "coord",
            ],
        )
        writer.writeheader()
        for node in sorted(nodes):
            is_detector = node < num_detectors
            writer.writerow(
                {
                    "node": node,
                    "label": node_label(node, num_detectors),
                    "is_detector": int(is_detector),
                    "is_boundary": int(not is_detector),
                    "is_final_detector": int(bool(graph.final_node_mask[node].item())) if is_detector else 0,
                    "detector_bit": int(detector_bits[node]) if is_detector else 0,
                    "coord": graph.coords[node].tolist(),
                }
            )


def main() -> None:
    args = parse_args()
    figure_dir = args.out_dir if args.out_dir is not None else args.figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    args.graph_dir.mkdir(parents=True, exist_ok=True)
    circuit = build_surface_code_circuit(args.distance, args.rounds, args.p, args.basis)
    graph = build_dem_graph(circuit, include_radius=True, radius=args.radius, add_self_loops=True, print_stats=False)
    edges = edge_records(graph)
    detectors, observables = sample_detector_data(circuit, args.shots, seed=args.seed)
    shot_idx = choose_shot(detectors, args.target_active)
    detector_bits = detectors[shot_idx]
    selected_detectors = choose_detector_subset(graph, edges, detector_bits, args.max_detectors)
    boundary_nodes = boundary_nodes_for_subset(graph, edges, selected_detectors)
    nodes = selected_detectors | boundary_nodes
    num_detectors = int(graph.detector_mask.sum().item())
    final_mask = graph.final_node_mask.cpu().numpy()[:num_detectors].astype(bool)
    active_nodes = set(int(i) for i in np.flatnonzero(detector_bits))
    active_final_nodes = active_nodes & set(int(i) for i in np.flatnonzero(final_mask))

    width = 1280
    height = 610
    elements = [
        '<text x="640" y="34" text-anchor="middle" font-family="Arial, sans-serif" font-size="21" font-weight="bold">'
        "Active-defect pooling on a real sampled detector pattern</text>",
        '<text x="640" y="58" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#555555">'
        "Orange detectors fired in this sample; gray detectors did not. Base pools are retained, active pools are added.</text>",
    ]
    graph_elements, _ = draw_graph_svg(
        graph,
        edges,
        nodes,
        detector_bits,
        origin_x=30,
        origin_y=90,
        width=480,
        height=390,
    )
    elements.extend(graph_elements)
    elements.extend(
        draw_pooling_panels(
            origin_x=555,
            origin_y=95,
            width=690,
            active_count=len(active_nodes),
            selected_detector_count=len(selected_detectors),
            total_detectors=num_detectors,
            active_final_count=len(active_final_nodes),
            final_count=int(final_mask.sum()),
        )
    )

    legend_y = 548
    elements.extend(
        [
            f'<circle cx="80" cy="{legend_y}" r="8" fill="#ffb347" stroke="#b45309" stroke-width="2" />',
            f'<text x="98" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12">active/fired detector</text>',
            f'<circle cx="245" cy="{legend_y}" r="7" fill="#d9d9d9" stroke="#666666" stroke-width="1.2" />',
            f'<text x="263" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12">inactive detector</text>',
            f'<circle cx="395" cy="{legend_y}" r="10" fill="none" stroke="#111111" stroke-width="1.1" />',
            f'<text x="413" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12">final-layer detector ring</text>',
            f'<rect x="588" y="{legend_y - 8}" width="16" height="16" fill="#eeeeee" stroke="#333333" stroke-width="1.4" />',
            f'<text x="614" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12">generic boundary</text>',
            f'<polygon points="765,{legend_y - 10} 775,{legend_y} 765,{legend_y + 10} 755,{legend_y}" fill="#eeeeee" stroke="#333333" stroke-width="1.4" />',
            f'<text x="788" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12">logical boundary</text>',
        ]
    )

    svg_path = figure_dir / f"{args.basename}.svg"
    csv_path = args.graph_dir / f"{args.basename}_nodes.csv"
    json_path = args.graph_dir / f"{args.basename}_metadata.json"
    write_svg(svg_path, width, height, elements)
    write_nodes_csv(csv_path, graph, nodes, detector_bits)

    metadata = {
        "circuit": {
            "distance": args.distance,
            "rounds": args.rounds,
            "p": args.p,
            "basis": args.basis,
            "num_detectors": circuit.num_detectors,
            "num_observables": circuit.num_observables,
        },
        "sampling": {
            "seed": args.seed,
            "shots": args.shots,
            "selected_shot_index": shot_idx,
            "observable": int(observables[shot_idx, 0] if observables.ndim == 2 else observables[shot_idx]),
            "active_detector_count": int(detector_bits.sum()),
            "active_final_detector_count": len(active_final_nodes),
        },
        "selected_nodes": {
            "detectors": sorted(selected_detectors),
            "boundaries": sorted(boundary_nodes),
            "active_detectors": sorted(active_nodes),
            "active_detectors_in_view": sorted(active_nodes & selected_detectors),
        },
        "readout_terms": {
            "base_readout": [
                "mean over all detector node embeddings",
                "mean over final-layer detector node embeddings",
                "mean over boundary node embeddings",
            ],
            "active_defect_readout": [
                "mean over active detector node embeddings",
                "sum over active detector node embeddings",
                "mean over active final-layer detector node embeddings",
                "sum over active final-layer detector node embeddings",
                "num_active_detectors / num_detectors",
                "num_active_final_detectors / num_final_detectors",
            ],
        },
        "outputs": {
            "svg": str(svg_path),
            "nodes_csv": str(csv_path),
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))

    print(f"Wrote {svg_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Selected shot index: {shot_idx}")
    print(f"Active detectors: {sorted(active_nodes)}")
    print(f"Active detectors in view: {sorted(active_nodes & selected_detectors)}")


if __name__ == "__main__":
    main()
