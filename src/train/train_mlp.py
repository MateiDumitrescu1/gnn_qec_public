"""Optional fixed-round detector MLP baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from src.data.stim_dataset import DetectorNpzDataset
from src.models.detector_mlp import DetectorMLP
from src.utils.artifacts import managed_run
from src.utils.checkpointing import save_checkpoint
from src.utils.seed import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    config = vars(args).copy()
    config["data"] = str(config["data"])
    dataset = DetectorNpzDataset(args.data, mode="raw")
    with managed_run("train", "mlp", config, distance=dataset.distance, scale=f"r{dataset.rounds}") as run:
        val_size = max(1, int(0.1 * len(dataset)))
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        device = torch.device(args.device)
        model = DetectorMLP(input_dim=dataset.detectors.shape[1]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_val = float("inf")
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_losses = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logit = model(batch["detectors"].to(device))
                loss = F.binary_cross_entropy_with_logits(logit, batch["y"].to(device).float())
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    logit = model(batch["detectors"].to(device))
                    loss = F.binary_cross_entropy_with_logits(logit, batch["y"].to(device).float())
                    val_losses.append(float(loss.item()))
            val_loss = float(np.mean(val_losses))
            run.append_metric(epoch=epoch, train_loss=float(np.mean(train_losses)), val_loss=val_loss)
            save_checkpoint(run.checkpoints_dir / "last.pt", model, optimizer, epoch=epoch, config=config)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(run.checkpoints_dir / "best.pt", model, optimizer, epoch=epoch, config=config)


if __name__ == "__main__":
    main()
