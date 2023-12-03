"""Unit and integration tests for PolyAttn models, optimizers, attention utilities, and CLI."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from polyattn import (
    Graphormer,
    MTAdam,
    NoamLR,
    PolyAttnModel,
    WeightedPolyGNN,
    compute_atom_attention_scores,
    compute_weighted_distance_matrix,
    sanitize_filename,
    set_seed,
)
from polyattn.featurizer import create_synthetic_polymer_dataset, parse_polymer_rules
import train as train_cli


class TestPolyAttn(unittest.TestCase):
    def setUp(self):
        set_seed(42)
        self.dataset = create_synthetic_polymer_dataset(
            num_samples=12, node_dim=16, edge_dim=8, min_atoms=5, max_atoms=10, seed=42
        )
        self.batch = next(iter(DataLoader(self.dataset, batch_size=4, shuffle=False)))

    def test_weighted_polygnn_forward_and_backward(self):
        model = WeightedPolyGNN(node_size=16, edge_size=8, readout_dim=32, depth=3)
        preds = model(self.batch)
        self.assertEqual(preds.shape, (4,))
        loss = torch.nn.functional.mse_loss(preds, self.batch.y.view(-1))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(grads), 0)

    def test_weighted_distance_matrix(self):
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        w_bonds = torch.tensor([1.0, 1.0, 0.5, 0.5], dtype=torch.float32)
        dist = compute_weighted_distance_matrix(edge_index, w_bonds, num_atoms=3, max_len=5, max_distance=10)
        self.assertEqual(dist.shape, (5, 5))
        self.assertEqual(int(dist[0, 0]), 0)
        self.assertEqual(int(dist[0, 1]), 1)
        self.assertEqual(int(dist[1, 2]), 2)  # 1 / 0.5 = 2
        self.assertEqual(int(dist[0, 2]), 3)  # 1 + 2 = 3
        self.assertEqual(int(dist[3, 4]), 10)  # padding bucket

    def test_polyattn_model_with_attention_and_simplex(self):
        model = PolyAttnModel(
            node_size=16,
            edge_size=8,
            hidden_dim=32,
            mpn_depth=2,
            use_attention=True,
            attn_layers=2,
            attn_heads=4,
            attn_ff_dim=64,
            rel_pos_buckets=10,
            dropout=0.0,
        )
        model.eval()
        preds, attns, lengths = model(self.batch, return_attns=True)
        self.assertEqual(preds.shape, (4,))
        self.assertEqual(len(attns), 2)
        max_atoms = int(lengths.max().item())
        self.assertEqual(attns[0].shape, (4, 4, max_atoms, max_atoms))

        # Every valid atom's attention row should sum to 1.0 and assign ~0 mass to padded tokens
        for b_idx in range(4):
            n_atoms = int(lengths[b_idx].item())
            row_sums = attns[0][b_idx, :, :n_atoms, :n_atoms].sum(dim=-1)
            self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))

    def test_polyattn_ablation_no_attention(self):
        model = PolyAttnModel(node_size=16, edge_size=8, hidden_dim=32, use_attention=False)
        preds, attns, _ = model(self.batch, return_attns=True)
        self.assertEqual(preds.shape, (4,))
        self.assertEqual(attns, [])

    def test_graphormer_variable_batch(self):
        model = Graphormer(
            num_layers=2,
            input_node_dim=16,
            node_dim=32,
            input_edge_dim=8,
            edge_dim=16,
            output_dim=1,
            n_heads=4,
            max_path_distance=8,
        )
        preds = model(self.batch)
        self.assertEqual(preds.shape, (4,))

    def test_mtadam_and_noam_lr_on_cpu(self):
        lin = torch.nn.Linear(4, 2)
        opt = MTAdam(lin.parameters(), lr=1e-2)
        x = torch.randn(5, 4)
        out = lin(x)
        loss_a = (out[:, 0] ** 2).mean()
        loss_b = ((out[:, 1] - 1.0) ** 2).mean()
        before = lin.weight.detach().clone()
        opt.step([loss_a, loss_b], ranks=[1.0, 1.0])
        self.assertFalse(torch.allclose(before, lin.weight.detach()))

        adam = torch.optim.AdamW(lin.parameters(), lr=1.0)
        sched = NoamLR(adam, model_size=64, warmup_steps=5)
        lrs = []
        for _ in range(8):
            adam.step()
            sched.step()
            lrs.append(adam.param_groups[0]["lr"])
        self.assertGreater(lrs[3], lrs[0])  # warmup rises
        self.assertLess(lrs[-1], lrs[4])    # post-warmup decays

    def test_parse_polymer_rules(self):
        # 50/50 random copolymer: incoming weights to [*:1] and [*:2] each sum to 1.0
        rules = ["1-2:0.5:0.5", "1-1:0.25:0.25", "2-2:0.25:0.25~100"]
        info, log_dp = parse_polymer_rules(rules)
        self.assertEqual(len(info), 3)
        self.assertAlmostEqual(log_dp, 3.0, places=5)
        with self.assertRaises(ValueError):
            parse_polymer_rules(["1-2:0.4:0.4"])

    def test_attention_score_aggregation_and_filename_sanitization(self):
        attn = torch.softmax(torch.randn(4, 8, 8), dim=-1)
        scores, low, high = compute_atom_attention_scores(attn, num_atoms=6)
        self.assertEqual(scores.shape, (6,))
        self.assertAlmostEqual(float(np.mean(scores)), 0.0, places=5)
        self.assertLessEqual(low, high)

        unsafe_smiles = "*Oc1ccc(S(=O)(=O)c2ccc(*)cc2)cc1"
        safe_name = sanitize_filename(unsafe_smiles)
        for bad_char in ("*", "/", "\\", ":", "?", '"', "<", ">", "|"):
            self.assertNotIn(bad_char, safe_name)

    def test_cli_synthetic_smoke_training(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            parser = train_cli.build_parser()
            args = parser.parse_args(
                [
                    "--mode", "synthetic",
                    "--model", "polyattn",
                    "--hidden-dim", "32",
                    "--attn-layers", "1",
                    "--attn-heads", "4",
                    "--epochs", "2",
                    "--batch-size", "8",
                    "--num-synthetic", "16",
                    "--device", "cpu",
                    "--save-dir", tmpdir,
                ]
            )
            _, metrics = train_cli.run_training(args)
            self.assertIn("rmse", metrics)
            self.assertTrue(np.isfinite(metrics["rmse"]))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "best_polyattn.pt")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "metrics.json")))


if __name__ == "__main__":
    unittest.main()
