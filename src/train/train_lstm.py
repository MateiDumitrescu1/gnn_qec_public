"""Train the paper-style LSTM decoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.stim_dataset import MultiRoundLSTMDataset, PrecomputedMultiRoundLSTMDataset, collate_lstm_batch
from src.eval.metrics import logical_fidelity
from src.models.paper_lstm import PaperLSTMDecoder, paper_lstm_loss
from src.utils.artifacts import load_yaml, managed_run
from src.utils.checkpointing import save_checkpoint
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model: PaperLSTMDecoder, loader: DataLoader, device: torch.device, aux_weight: float) -> dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    losses: list[float] = []
    probs: list[np.ndarray] = []
    preds: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    round_values: list[np.ndarray] = []
    for batch in loader:
        x_seq = batch["x_seq"].to(device, non_blocking=True)
        x_final = batch["x_final"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        seq_len = batch.get("seq_len")
        if seq_len is not None:
            seq_len = seq_len.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            main_logit, aux_logit = model(x_seq, x_final, seq_len=seq_len)
            loss = paper_lstm_loss(main_logit, aux_logit, y, aux_weight=aux_weight)
        losses.append(float(loss.item()))
        prob = torch.sigmoid(main_logit).float().cpu().numpy()
        probs.append(prob)
        preds.append((prob > 0.5).astype(np.uint8))
        ys.append(y.cpu().numpy().astype(np.uint8))
        if "rounds" in batch:
            round_values.append(batch["rounds"].cpu().numpy())
    pred = np.concatenate(preds)
    prob_all = np.concatenate(probs)
    y_all = np.concatenate(ys)
    rounds_all = np.concatenate(round_values) if round_values else np.zeros_like(y_all)
    p_l = float(np.mean(pred != y_all))
    round_metrics = []
    for round_count in sorted(np.unique(rounds_all).astype(int).tolist()):
        mask = rounds_all == round_count
        if not np.any(mask):
            continue
        round_pred = pred[mask]
        round_y = y_all[mask]
        round_prob = prob_all[mask]
        round_metrics.append(
            {
                "rounds": int(round_count),
                "n": int(mask.sum()),
                "p_L": float(np.mean(round_pred != round_y)),
                "label_positive_rate": float(np.mean(round_y)),
                "pred_positive_rate": float(np.mean(round_pred)),
                "prob_mean": float(np.mean(round_prob)),
                "prob_min": float(np.min(round_prob)),
                "prob_max": float(np.max(round_prob)),
            }
        )
    return {
        "loss": float(np.mean(losses)),
        "p_L": p_l,
        "F_L": logical_fidelity(p_l),
        "label_positive_rate": float(np.mean(y_all)),
        "pred_positive_rate": float(np.mean(pred)),
        "round_metrics": round_metrics,
    }


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    cfg["config_path"] = str(args.config)
    seed_everything(int(cfg.get("seed", 1234)))
    torch.set_float32_matmul_precision("high")
    data_dir = Path(cfg["data_dir"])
    paths = sorted(data_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz files found in {data_dir}. Generate data first.")

    with managed_run(
        stage="train",
        model="lstm",
        config=cfg,
        distance=int(cfg["distance"]),
        scale=f"{int(cfg['shots_per_round']) * len(cfg['train_rounds'])}",
    ) as run:
        if bool(cfg.get("precompute_lstm_inputs", True)):
            dataset = PrecomputedMultiRoundLSTMDataset(paths)
            n_step_features = dataset.n_step_features
            n_final_features = dataset.n_final_features
            collate_fn = None
        else:
            dataset = MultiRoundLSTMDataset(paths)
            n_step_features = max(ds.partition.max_step_features for ds in dataset.datasets)
            n_final_features = max(ds.partition.num_final_features for ds in dataset.datasets)
            collate_fn = collate_lstm_batch
        val_size = max(1, int(0.1 * len(dataset)))
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(int(cfg.get("seed", 1234))),
        )
        device = torch.device(args.device)
        pin_memory = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg.get("batch_size", 256)),
            shuffle=True,
            num_workers=int(cfg.get("num_workers", 0)),
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=int(cfg.get("batch_size", 256)),
            shuffle=False,
            num_workers=int(cfg.get("num_workers", 0)),
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        run.write_status(
            "running",
            device=str(device),
            cuda_device=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            n_step_features=n_step_features,
            n_final_features=n_final_features,
            num_samples=len(dataset),
        )
        model = PaperLSTMDecoder(
            n_step_features=n_step_features,
            n_final_features=n_final_features,
            hidden_dim=int(cfg.get("hidden_dim", 64)),
            dropout=float(cfg.get("dropout", 0.2)),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("learning_rate", 1e-3)))
        best_val = float("inf")
        stale_epochs = 0
        patience = int(cfg.get("patience", 20))
        aux_weight = float(cfg.get("aux_weight", 0.5))
        use_amp = device.type == "cuda" and bool(cfg.get("mixed_precision", True))

        for epoch in range(1, int(cfg.get("max_epochs", 100)) + 1):
            model.train()
            train_losses: list[float] = []
            for batch in tqdm(train_loader, desc=f"LSTM epoch {epoch}"):
                optimizer.zero_grad(set_to_none=True)
                x_seq = batch["x_seq"].to(device, non_blocking=True)
                x_final = batch["x_final"].to(device, non_blocking=True)
                y = batch["y"].to(device, non_blocking=True)
                seq_len = batch.get("seq_len")
                if seq_len is not None:
                    seq_len = seq_len.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    main_logit, aux_logit = model(x_seq, x_final, seq_len=seq_len)
                    loss = paper_lstm_loss(main_logit, aux_logit, y, aux_weight=aux_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(float(loss.item()))

            val = evaluate(model, val_loader, device, aux_weight)
            train_loss = float(np.mean(train_losses))
            run.append_metric(epoch=epoch, train_loss=train_loss, **{f"val_{k}": v for k, v in val.items()})
            save_checkpoint(
                run.checkpoints_dir / "last.pt",
                model,
                optimizer,
                epoch=epoch,
                n_step_features=n_step_features,
                n_final_features=n_final_features,
                config=cfg,
            )
            if val["loss"] < best_val:
                best_val = val["loss"]
                stale_epochs = 0
                save_checkpoint(
                    run.checkpoints_dir / "best.pt",
                    model,
                    optimizer,
                    epoch=epoch,
                    best_val_loss=best_val,
                    n_step_features=n_step_features,
                    n_final_features=n_final_features,
                    config=cfg,
                )
            else:
                stale_epochs += 1
            if stale_epochs >= patience:
                break
        run.write_status(
            "completed",
            checkpoint_paths=[str(run.checkpoints_dir / "best.pt"), str(run.checkpoints_dir / "last.pt")],
        )


if __name__ == "__main__":
    main()
