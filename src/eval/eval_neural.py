"""Evaluate trained neural decoders on fresh Stim samples."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data.data_utils import build_surface_code_circuit, sample_detector_data
from src.data.graph_builder import DetectorGraph
from src.data.stim_dataset import make_detector_partition, partition_detector_batch
from src.eval.metrics import logical_failure_probability, logical_fidelity
from src.models.edge_feature_gnn import EdgeFeatureGNN
from src.models.fixed_graph_gnn import FixedGraphGNN
from src.models.paper_lstm import PaperLSTMDecoder
from src.train.train_gnn import build_graph_for_config, forward_model, resolved_model_name
from src.utils.artifacts import append_csv_row, managed_run


FIELDNAMES = [
    "run_id",
    "model",
    "distance",
    "p",
    "rounds",
    "num_train_samples",
    "num_eval_samples",
    "p_L",
    "F_L",
    "threshold",
    "epsilon_L_fit_id_or_blank",
    "wall_time_train_seconds",
    "wall_time_eval_seconds",
    "checkpoint_path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lstm", "gnn", "edge_feature_gnn"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--p", type=float, default=0.001)
    parser.add_argument("--basis", type=str, default="z")
    parser.add_argument("--rounds", type=int, nargs="+", required=True)
    parser.add_argument("--shots", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=9090)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--aggregate", type=Path, default=Path("results/aggregate/eval_d3_p0.001.csv"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_lstm(payload: dict, device: torch.device) -> PaperLSTMDecoder:
    cfg = payload.get("config", {})
    model = PaperLSTMDecoder(
        n_step_features=int(payload["n_step_features"]),
        n_final_features=int(payload["n_final_features"]),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        dropout=float(cfg.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def load_gnn(
    payload: dict,
    graph: DetectorGraph,
    device: torch.device,
) -> tuple[nn.Module, bool]:
    cfg = payload.get("config", {})
    node_feature_dim = 1 + int(graph.static_node_features.shape[1])
    model_name = resolved_model_name(cfg)
    if model_name == "edge_feature_gnn":
        model = EdgeFeatureGNN(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=int(graph.edge_attr.shape[1]),
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_layers=int(cfg.get("num_layers", 6)),
            dropout=float(cfg.get("dropout", 0.1)),
            use_active_pooling=bool(cfg.get("use_active_pooling", False)),
            aggregation=str(cfg.get("aggregation", "mean")),
        ).to(device)
    else:
        model = FixedGraphGNN(
            node_feature_dim=node_feature_dim,
            hidden_dim=int(cfg.get("hidden_dim", 128)),
            num_layers=int(cfg.get("num_layers", 6)),
            dropout=float(cfg.get("dropout", 0.1)),
        ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, model_name == "edge_feature_gnn"


def checkpoint_threshold(payload: dict, round_count: int, cli_threshold: float | None) -> float:
    if cli_threshold is not None:
        return float(cli_threshold)
    thresholds = payload.get("calibrated_threshold_by_round", {})
    threshold = thresholds.get(str(round_count), thresholds.get(round_count))
    if threshold is not None:
        return float(threshold)
    if payload.get("calibrated_threshold") is not None:
        return float(payload["calibrated_threshold"])
    return 0.5


def main() -> None:
    args = parse_args()
    config = vars(args).copy()
    config["checkpoint"] = str(config["checkpoint"])
    config["aggregate"] = str(config["aggregate"])
    device = torch.device(args.device)
    try:
        payload = torch.load(args.checkpoint, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(args.checkpoint, map_location=device)
    with managed_run("eval", args.model, config, distance=args.distance, scale=f"{args.shots}shots") as run:
        model = None
        use_edge_features = False
        cfg = payload.get("config", {})
        for round_count in args.rounds:
            circuit = build_surface_code_circuit(args.distance, round_count, args.p, args.basis)
            dets, obs = sample_detector_data(circuit, args.shots, seed=args.seed + round_count)
            start = time.perf_counter()
            with torch.no_grad():
                if args.model == "lstm":
                    if model is None:
                        model = load_lstm(payload, device)
                    partition = make_detector_partition(args.distance, round_count, args.p, args.basis)
                    x_seq, x_final = partition_detector_batch(dets, partition)
                    seq_len = torch.full((x_seq.shape[0],), x_seq.shape[1], dtype=torch.long, device=device)
                    logit, _ = model(
                        torch.from_numpy(x_seq).to(device),
                        torch.from_numpy(x_final).to(device),
                        seq_len=seq_len,
                    )
                else:
                    graph = build_graph_for_config(circuit, cfg)
                    if model is None:
                        model, use_edge_features = load_gnn(payload, graph, device)
                    logit = forward_model(
                        model,
                        torch.from_numpy(dets.astype(np.float32)).to(device),
                        graph,
                        device,
                        use_edge_features,
                    )
                threshold = checkpoint_threshold(payload, round_count, args.threshold)
                pred = (torch.sigmoid(logit) > threshold).cpu().numpy().astype(np.uint8)
            wall_time = time.perf_counter() - start
            p_l = logical_failure_probability(pred, obs)
            row = {
                "run_id": run.run_id,
                "model": args.model,
                "distance": args.distance,
                "p": args.p,
                "rounds": round_count,
                "num_train_samples": payload.get("config", {}).get("shots_per_round", ""),
                "num_eval_samples": args.shots,
                "p_L": p_l,
                "F_L": logical_fidelity(p_l),
                "threshold": threshold,
                "epsilon_L_fit_id_or_blank": "",
                "wall_time_train_seconds": "",
                "wall_time_eval_seconds": wall_time,
                "checkpoint_path": str(args.checkpoint),
            }
            append_csv_row(run.root / "eval.csv", row, FIELDNAMES)
            append_csv_row(args.aggregate, row, FIELDNAMES)
            run.append_metric(**row)


if __name__ == "__main__":
    main()
