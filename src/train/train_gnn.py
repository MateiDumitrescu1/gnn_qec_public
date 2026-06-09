"""Train the fixed-topology detector GNN."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.data_utils import build_surface_code_circuit
from src.data.graph_builder import DetectorGraph, build_dem_graph, build_detector_graph
from src.data.stim_dataset import DetectorNpzDataset
from src.eval.metrics import binary_classification_metrics
from src.models.edge_feature_gnn import EdgeFeatureGNN
from src.models.fixed_graph_gnn import FixedGraphGNN
from src.utils.artifacts import load_yaml, managed_run, write_json
from src.utils.checkpointing import save_checkpoint
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def make_loaders(
    path: Path,
    batch_size: int,
    seed: int,
    pin_memory: bool,
) -> tuple[DetectorNpzDataset, DataLoader, DataLoader]:
    dataset = DetectorNpzDataset(path, mode="raw")
    indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    split = max(1, int(0.9 * len(indices)))
    train_idx = indices[:split].tolist()
    val_idx = indices[split:].tolist() or indices[-1:].tolist()
    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=pin_memory,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
        num_workers=0,
    )
    return dataset, train_loader, val_loader


@torch.no_grad()
def evaluate_round(
    model: nn.Module,
    loader: DataLoader,
    graph: DetectorGraph,
    device: torch.device,
    use_amp: bool,
    use_edge_features: bool,
    loss_name: str,
    focal_gamma: float,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    probs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for batch in loader:
        detectors = batch["detectors"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logit = forward_model(model, detectors, graph, device, use_edge_features)
            loss = binary_loss_with_logits(logit, y.float(), loss_name=loss_name, focal_gamma=focal_gamma)
        losses.append(float(loss.item()))
        probs.append(torch.sigmoid(logit).float().cpu().numpy())
        ys.append(y.cpu().numpy().astype(np.uint8))
    prob = np.concatenate(probs)
    y_all = np.concatenate(ys)
    return {"loss": float(np.mean(losses)), **binary_classification_metrics(prob, y_all)}


def next_batch(loader: DataLoader, iterator: Iterator) -> tuple[dict[str, torch.Tensor], Iterator]:
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def binary_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_name: str,
    focal_gamma: float,
) -> torch.Tensor:
    if loss_name == "bce":
        return F.binary_cross_entropy_with_logits(logits, targets)
    if loss_name == "focal_bce":
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        return (((1.0 - p_t) ** focal_gamma) * bce).mean()
    raise ValueError(f"Unknown loss: {loss_name}")


def resolved_model_name(cfg: dict[str, object]) -> str:
    model = str(cfg.get("model", "fixed_graph_gnn"))
    if model in {"gnn", "fixed_graph_gnn"}:
        return "fixed_graph_gnn"
    if model == "edge_feature_gnn":
        return "edge_feature_gnn"
    raise ValueError(f"Unknown GNN model: {model}")


def build_graph_for_config(circuit, cfg: dict[str, object]) -> DetectorGraph:
    graph_type = str(cfg.get("graph_type", "radius"))
    graph_radius = float(cfg.get("graph_radius", 0.6))
    add_self_loops = bool(cfg.get("add_self_loops", True))
    if graph_type == "radius":
        return build_detector_graph(
            circuit,
            radius=graph_radius,
            add_self_loops=add_self_loops,
            print_stats=True,
        )
    if graph_type in {"dem", "dem_plus_radius"}:
        return build_dem_graph(
            circuit,
            include_radius=graph_type == "dem_plus_radius",
            radius=graph_radius,
            add_boundary_nodes=True,
            add_self_loops=add_self_loops,
            print_stats=True,
        )
    raise ValueError(f"Unknown graph_type: {graph_type}")


def forward_model(
    model: nn.Module,
    detectors: torch.Tensor,
    graph: DetectorGraph,
    device: torch.device,
    use_edge_features: bool,
) -> torch.Tensor:
    static = graph.static_node_features.to(device)
    edge_index = graph.edge_index.to(device)
    final_mask = graph.final_node_mask.to(device)
    if not use_edge_features:
        return model(detectors, static, edge_index, final_mask)
    return model(
        detectors,
        static,
        edge_index,
        graph.edge_attr.to(device),
        final_mask,
        graph.detector_mask.to(device),
        graph.boundary_mask.to(device),
    )


def calibrated_thresholds_by_round(vals: list[dict[str, float]]) -> dict[str, float]:
    return {str(int(v["rounds"])): float(v["best_threshold"]) for v in vals if "best_threshold" in v}


def checkpoint_metadata(
    *,
    epoch: int,
    cfg: dict[str, object],
    metrics: dict[str, object],
    selection_metric: str,
) -> dict[str, object]:
    thresholds_by_round = calibrated_thresholds_by_round(metrics.get("val_round_metrics", []))
    metadata: dict[str, object] = {
        "epoch": epoch,
        "config": cfg,
        "selection_metric": selection_metric,
        "metrics": metrics,
        "calibrated_threshold_by_round": thresholds_by_round,
    }
    if len(thresholds_by_round) == 1:
        metadata["calibrated_threshold"] = next(iter(thresholds_by_round.values()))
    return metadata


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    cfg["config_path"] = str(args.config)
    seed = int(cfg.get("seed", 1234))
    seed_everything(seed)
    torch.set_float32_matmul_precision("high")
    data_dir = Path(cfg["data_dir"])
    paths = sorted(data_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in {data_dir}. Generate data first.")

    with managed_run(
        stage="train",
        model="gnn",
        config=cfg,
        distance=int(cfg["distance"]),
        scale=f"{int(cfg['shots_per_round']) * len(cfg['train_rounds'])}",
    ) as run:
        batch_size = int(cfg.get("batch_size", 512))
        device = torch.device(args.device)
        pin_memory = device.type == "cuda"
        model_name = resolved_model_name(cfg)
        graph_type = str(cfg.get("graph_type", "radius"))
        use_edge_features = model_name == "edge_feature_gnn"
        use_active_pooling = bool(cfg.get("use_active_pooling", False))
        aggregation = str(cfg.get("aggregation", "mean"))
        loss_name = str(cfg.get("loss", "bce"))
        focal_gamma = float(cfg.get("focal_gamma", 2.0))
        if not use_edge_features and graph_type != "radius":
            raise ValueError("DEM graph types require model: edge_feature_gnn")
        round_data = []
        for i, path in enumerate(paths):
            dataset, train_loader, val_loader = make_loaders(path, batch_size, seed + i, pin_memory)
            circuit = build_surface_code_circuit(dataset.distance, dataset.rounds, dataset.p, dataset.basis)
            graph = build_graph_for_config(circuit, cfg)
            round_data.append((dataset, graph, train_loader, val_loader))
        write_json(run.root / "graph_stats.json", {str(ds.rounds): graph.stats for ds, graph, _, _ in round_data})

        node_feature_dim = 1 + int(round_data[0][1].static_node_features.shape[1])
        edge_feature_dim = int(round_data[0][1].edge_attr.shape[1])
        run.write_status(
            "running",
            device=str(device),
            cuda_device=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            model_name=model_name,
            graph_type=graph_type,
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            graph_radius=float(cfg.get("graph_radius", 0.6)),
            use_active_pooling=use_active_pooling,
            aggregation=aggregation if use_edge_features else None,
            loss=loss_name,
            focal_gamma=focal_gamma if loss_name == "focal_bce" else None,
            rounds=[int(ds.rounds) for ds, _, _, _ in round_data],
            num_samples=int(sum(len(ds) for ds, _, _, _ in round_data)),
        )
        if use_edge_features:
            model = EdgeFeatureGNN(
                node_feature_dim=node_feature_dim,
                edge_feature_dim=edge_feature_dim,
                hidden_dim=int(cfg.get("hidden_dim", 128)),
                num_layers=int(cfg.get("num_layers", 6)),
                dropout=float(cfg.get("dropout", 0.1)),
                use_active_pooling=use_active_pooling,
                aggregation=aggregation,
            ).to(device)
        else:
            model = FixedGraphGNN(
                node_feature_dim=node_feature_dim,
                hidden_dim=int(cfg.get("hidden_dim", 128)),
                num_layers=int(cfg.get("num_layers", 6)),
                dropout=float(cfg.get("dropout", 0.1)),
            ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.get("learning_rate", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
        )
        best_loss = float("inf")
        best_p_l = float("inf")
        stale_epochs = 0
        patience = int(cfg.get("patience", 20))
        use_amp = device.type == "cuda" and bool(cfg.get("mixed_precision", True))
        mixed_round_mode = len(round_data) > 1 and str(cfg.get("round_sampling", "uniform")) == "uniform"
        rng = np.random.default_rng(seed)

        for epoch in range(1, int(cfg.get("max_epochs", 100)) + 1):
            model.train()
            train_losses: list[float] = []
            if mixed_round_mode:
                iterators = [iter(train_loader) for _, _, train_loader, _ in round_data]
                steps_per_epoch = int(
                    cfg.get("steps_per_epoch", max(len(train_loader) for _, _, train_loader, _ in round_data) * len(round_data))
                )
                progress = tqdm(range(steps_per_epoch), desc=f"GNN epoch {epoch} mixed")
                for _ in progress:
                    round_idx = int(rng.integers(0, len(round_data)))
                    dataset, graph, train_loader, _ = round_data[round_idx]
                    batch, iterators[round_idx] = next_batch(train_loader, iterators[round_idx])
                    optimizer.zero_grad(set_to_none=True)
                    detectors = batch["detectors"].to(device, non_blocking=True)
                    y = batch["y"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logit = forward_model(model, detectors, graph, device, use_edge_features)
                        loss = binary_loss_with_logits(
                            logit,
                            y.float(),
                            loss_name=loss_name,
                            focal_gamma=focal_gamma,
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_losses.append(float(loss.item()))
            else:
                for dataset, graph, train_loader, _ in round_data:
                    for batch in tqdm(train_loader, desc=f"GNN epoch {epoch} r={dataset.rounds}"):
                        optimizer.zero_grad(set_to_none=True)
                        detectors = batch["detectors"].to(device, non_blocking=True)
                        y = batch["y"].to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            logit = forward_model(model, detectors, graph, device, use_edge_features)
                            loss = binary_loss_with_logits(
                                logit,
                                y.float(),
                                loss_name=loss_name,
                                focal_gamma=focal_gamma,
                            )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        train_losses.append(float(loss.item()))

            vals = [
                {
                    "rounds": int(dataset.rounds),
                    **evaluate_round(
                        model,
                        val_loader,
                        graph,
                        device,
                        use_amp,
                        use_edge_features,
                        loss_name,
                        focal_gamma,
                    ),
                }
                for dataset, graph, _, val_loader in round_data
            ]
            weights = np.asarray([len(val_loader.dataset) for _, _, _, val_loader in round_data], dtype=np.float64)
            weights = weights / weights.sum()
            val_loss = float(np.sum([w * v["loss"] for w, v in zip(weights, vals)]))
            val_p_l = float(np.sum([w * v["p_L"] for w, v in zip(weights, vals)]))
            epoch_metrics: dict[str, object] = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "val_loss": val_loss,
                "val_p_L": val_p_l,
                "val_accuracy": float(1.0 - val_p_l),
                "val_label_positive_rate": float(np.sum([w * v["label_positive_rate"] for w, v in zip(weights, vals)])),
                "val_pred_positive_rate": float(np.sum([w * v["pred_positive_rate"] for w, v in zip(weights, vals)])),
                "val_prob_mean": float(np.sum([w * v["prob_mean"] for w, v in zip(weights, vals)])),
                "val_roc_auc": float(np.sum([w * v["roc_auc"] for w, v in zip(weights, vals)])),
                "val_pr_auc": float(np.sum([w * v["pr_auc"] for w, v in zip(weights, vals)])),
                "val_best_threshold_p_L": float(np.sum([w * v["best_threshold_p_L"] for w, v in zip(weights, vals)])),
                "val_round_metrics": vals,
            }
            run.append_metric(
                **epoch_metrics,
            )
            save_checkpoint(
                run.checkpoints_dir / "last.pt",
                model,
                optimizer,
                **checkpoint_metadata(
                    epoch=epoch,
                    cfg=cfg,
                    metrics=epoch_metrics,
                    selection_metric="last",
                ),
            )
            if val_loss < best_loss:
                best_loss = val_loss
                stale_epochs = 0
                metadata = checkpoint_metadata(
                    epoch=epoch,
                    cfg=cfg,
                    metrics=epoch_metrics,
                    selection_metric="val_loss",
                )
                save_checkpoint(run.checkpoints_dir / "best_loss.pt", model, optimizer, **metadata)
                save_checkpoint(run.checkpoints_dir / "best.pt", model, optimizer, **metadata)
            else:
                stale_epochs += 1
            if val_p_l < best_p_l:
                best_p_l = val_p_l
                save_checkpoint(
                    run.checkpoints_dir / "best_p_L.pt",
                    model,
                    optimizer,
                    **checkpoint_metadata(
                        epoch=epoch,
                        cfg=cfg,
                        metrics=epoch_metrics,
                        selection_metric="val_p_L",
                    ),
                )
            if stale_epochs >= patience:
                break
        run.write_status(
            "completed",
            checkpoint_paths=[
                str(run.checkpoints_dir / "best.pt"),
                str(run.checkpoints_dir / "best_loss.pt"),
                str(run.checkpoints_dir / "best_p_L.pt"),
                str(run.checkpoints_dir / "last.pt"),
            ],
            best_val_loss=best_loss,
            best_val_p_L=best_p_l,
        )


if __name__ == "__main__":
    main()
