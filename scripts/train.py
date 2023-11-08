#!/usr/bin/env python
"""Command-line training and evaluation script for PolyAttn and baseline GNN models.

Supports:
  - `--mode synthetic`: Self-contained CPU smoke training/evaluation on synthetic weighted
    polymer graphs (no external data files required).
  - `--mode preprocessed --data-dir <dir>`: Training on preprocessed PyG `.pt` bundles.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyattn.featurizer import PreprocessedPolymerDataset, create_synthetic_polymer_dataset
from polyattn.graphormer import Graphormer
from polyattn.model import PolyAttnModel
from polyattn.optim import NoamLR, param_count, regression_metrics, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate PolyAttn models.")
    parser.add_argument("--mode", choices=["synthetic", "preprocessed"], default="synthetic")
    parser.add_argument("--data-dir", type=str, default="", help="Directory containing train.pt/val.pt.")
    parser.add_argument("--target-key", choices=["ea", "ip"], default="ea")
    parser.add_argument("--model", choices=["polyattn", "polygnn", "graphormer"], default="polyattn")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--mpn-depth", type=int, default=3)
    parser.add_argument("--attn-layers", type=int, default=2)
    parser.add_argument("--attn-heads", type=int, default=4)
    parser.add_argument("--rel-pos-buckets", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-norm", type=float, default=10.0)
    parser.add_argument("--num-synthetic", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def resolve_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(args: argparse.Namespace, node_dim: int, edge_dim: int) -> nn.Module:
    if args.model == "polyattn":
        return PolyAttnModel(
            node_size=node_dim,
            edge_size=edge_dim,
            hidden_dim=args.hidden_dim,
            mpn_depth=args.mpn_depth,
            use_attention=True,
            attn_layers=args.attn_layers,
            attn_heads=args.attn_heads,
            attn_ff_dim=args.hidden_dim * 2,
            rel_pos_buckets=args.rel_pos_buckets,
            dropout=args.dropout,
        )
    if args.model == "polygnn":
        return PolyAttnModel(
            node_size=node_dim,
            edge_size=edge_dim,
            hidden_dim=args.hidden_dim,
            mpn_depth=args.mpn_depth,
            use_attention=False,
        )
    return Graphormer(
        num_layers=args.attn_layers,
        input_node_dim=node_dim,
        node_dim=args.hidden_dim,
        input_edge_dim=edge_dim,
        edge_dim=max(16, args.hidden_dim // 2),
        output_dim=1,
        n_heads=args.attn_heads,
        max_path_distance=args.rel_pos_buckets,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds, targets = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        preds.append(out.view(-1).cpu().numpy())
        targets.append(batch.y.view(-1).cpu().numpy())
    return regression_metrics(np.concatenate(targets), np.concatenate(preds))


def run_training(args: argparse.Namespace) -> Tuple[nn.Module, Dict[str, float]]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    set_seed(args.seed)
    device = resolve_device(args.device)

    if args.mode == "synthetic":
        all_data = create_synthetic_polymer_dataset(
            num_samples=args.num_synthetic,
            node_dim=32,
            edge_dim=16,
            seed=args.seed,
        )
        split = max(1, int(0.8 * len(all_data)))
        train_ds, val_ds = all_data[:split], all_data[split:]
    else:
        if not args.data_dir:
            raise ValueError("--data-dir is required when --mode=preprocessed.")
        train_ds = PreprocessedPolymerDataset(args.data_dir, phase="train", target_key=args.target_key)
        val_ds = PreprocessedPolymerDataset(args.data_dir, phase="val", target_key=args.target_key)

    sample = train_ds[0]
    node_dim = int(sample.x.size(-1))
    edge_dim = int(sample.edge_attr.size(-1))

    model = build_model(args, node_dim=node_dim, edge_dim=edge_dim).to(device)
    logging.info("Model=%s | params=%d | device=%s", args.model, param_count(model), device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = NoamLR(optimizer, model_size=args.hidden_dim, warmup_steps=args.warmup_steps)

    best_val_rmse = float("inf")
    final_metrics: Dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch).view(-1)
            target = batch.y.view(-1)
            loss = torch.sqrt(F.mse_loss(pred, target) + 1e-8)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.item()))

        val_metrics = evaluate(model, val_loader, device)
        final_metrics = val_metrics
        logging.info(
            "Epoch %02d/%02d | train_rmse=%.4f | val_rmse=%.4f | val_r2=%.4f",
            epoch,
            args.epochs,
            float(np.mean(epoch_losses)),
            val_metrics["rmse"],
            val_metrics["r2"],
        )

        if args.save_dir and val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            os.makedirs(args.save_dir, exist_ok=True)
            ckpt_path = os.path.join(args.save_dir, f"best_{args.model}.pt")
            torch.save({"args": vars(args), "state_dict": model.state_dict()}, ckpt_path)
            with open(os.path.join(args.save_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                json.dump(val_metrics, fh, indent=2)

    return model, final_metrics


if __name__ == "__main__":
    parser = build_parser()
    run_training(parser.parse_args())
