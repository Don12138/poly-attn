"""Relative-distance multi-head graph attention (Transformer-XL style) for polymers.

Combines weighted Floyd-Warshall shortest-path distances (using reciprocal stochastic
bond weights `1 / w_bonds`) with sinusoidal relative positional encodings and learnable
per-head biases (`u`, `v`), returning per-layer attention matrices for atom-level
interpretability.
"""

import math
from typing import List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn


def sequence_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Create a boolean validity mask of shape (batch_size, max_len)."""
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


def compute_weighted_distance_matrix(
    edge_index: torch.Tensor,
    w_bonds: torch.Tensor,
    num_atoms: int,
    max_len: int,
    max_distance: int = 10,
) -> torch.Tensor:
    """Compute a padded pairwise shortest-path distance matrix weighted by `1 / w_bonds`.

    Unreachable pairs and padding positions are assigned `max_distance` (the padding bucket).
    """
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(range(num_atoms))

    edges = edge_index.detach().cpu().t().tolist()
    inv_weights = torch.reciprocal(w_bonds.detach().cpu().clamp(min=1e-6)).tolist()
    for (src, dst), weight in zip(edges, inv_weights):
        graph.add_edge(int(src), int(dst), weight=float(weight))

    dist_np = nx.floyd_warshall_numpy(graph, nodelist=list(range(num_atoms)))
    dist_np = np.where(np.isfinite(dist_np), np.rint(dist_np), max_distance)
    dist_np = np.clip(dist_np, 0, max_distance).astype(np.int64)

    padded = np.full((max_len, max_len), max_distance, dtype=np.int64)
    padded[:num_atoms, :num_atoms] = dist_np
    return torch.from_numpy(padded)


def get_sin_encodings(rel_pos_buckets: int, model_dim: int) -> torch.Tensor:
    """Build fixed sinusoidal encodings for discrete graph-distance buckets plus a pad row."""
    pe = torch.zeros(rel_pos_buckets + 1, model_dim, dtype=torch.float32)
    position = torch.arange(0, rel_pos_buckets, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, model_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / model_dim)
    )
    pe[:-1, 0::2] = torch.sin(position * div_term)
    pe[:-1, 1::2] = torch.cos(position * div_term[: pe.shape[1] // 2])
    return pe


class PositionwiseFeedForward(nn.Module):
    """Pre-LayerNorm two-layer Transformer feed-forward block with residual connection."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_norm(x)
        h = self.dropout_1(self.act(self.w_1(h)))
        h = self.dropout_2(self.w_2(h))
        return x + h


class MultiHeadedRelAttention(nn.Module):
    """Multi-head self-attention with relative graph-distance encodings (Transformer-XL style)."""

    def __init__(
        self,
        head_count: int,
        model_dim: int,
        dropout: float,
        rel_pos_buckets: int,
        u: nn.Parameter,
        v: nn.Parameter,
    ):
        super().__init__()
        if model_dim % head_count != 0:
            raise ValueError(
                f"model_dim ({model_dim}) must be divisible by head_count ({head_count})."
            )
        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.head_count = head_count
        self.rel_pos_buckets = rel_pos_buckets

        self.linear_query = nn.Linear(model_dim, model_dim)
        self.linear_keys = nn.Linear(model_dim, model_dim)
        self.linear_values = nn.Linear(model_dim, model_dim)
        self.final_linear = nn.Linear(model_dim, model_dim)

        self.relative_pe = nn.Embedding.from_pretrained(
            embeddings=get_sin_encodings(rel_pos_buckets, model_dim),
            freeze=True,
            padding_idx=rel_pos_buckets,
        )
        self.u = u
        self.v = v
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor,
        distances: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute relative-distance self-attention.

        Args:
            inputs: (batch, max_atoms, model_dim)
            pad_mask: boolean mask of shape (batch, 1, max_atoms), True where padded
            distances: integer bucket tensor of shape (batch, max_atoms, max_atoms)
        Returns:
            output: (batch, max_atoms, model_dim)
            attns: (batch, head_count, max_atoms, max_atoms)
        """
        batch_size, seq_len, _ = inputs.shape
        h = self.head_count
        d = self.dim_per_head

        def shape(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(batch_size, seq_len, h, d).transpose(1, 2)

        def unshape(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, h * d)

        query = shape(self.linear_query(inputs))  # (B, H, T, d)
        key = shape(self.linear_keys(inputs))     # (B, H, T, d)
        value = shape(self.linear_values(inputs)) # (B, H, T, d)

        u = self.u.view(1, h, 1, d)
        v = self.v.view(1, h, 1, 1, d)

        # Content-to-content + content bias term: (B, H, T, T)
        a_c = torch.matmul(query + u, key.transpose(2, 3))

        # Relative graph-distance term: (B, H, T, T)
        clipped_dist = distances.clamp(0, self.rel_pos_buckets)
        rel_emb = self.relative_pe(clipped_dist).view(batch_size, seq_len, seq_len, h, d)
        rel_emb_t = rel_emb.permute(0, 3, 1, 4, 2)  # (B, H, T, d, T)
        b_d = torch.matmul(query.unsqueeze(-2) + v, rel_emb_t).squeeze(-2)

        scores = (a_c + b_d) / math.sqrt(d)
        scores = scores.masked_fill(pad_mask.unsqueeze(1), -1e9)

        attn = self.softmax(scores)
        drop_attn = self.dropout(attn)
        context = unshape(torch.matmul(drop_attn, value))
        output = self.final_linear(context)
        return output, attn


class GraphAttnLayer(nn.Module):
    """Single Transformer-XL style relative graph-attention encoder layer."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        d_ff: int,
        dropout: float,
        attention_dropout: float,
        rel_pos_buckets: int,
        u: nn.Parameter,
        v: nn.Parameter,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.self_attn = MultiHeadedRelAttention(
            head_count=heads,
            model_dim=d_model,
            dropout=attention_dropout,
            rel_pos_buckets=rel_pos_buckets,
            u=u,
            v=v,
        )
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor,
        distances: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = self.layer_norm(inputs)
        context, attns = self.self_attn(normed, pad_mask=pad_mask, distances=distances)
        out = self.feed_forward(inputs + self.dropout(context))
        return out, attns


class PolyAttnEncoder(nn.Module):
    """Stacked relative-distance self-attention encoder over padded polymer atom graphs."""

    def __init__(
        self,
        num_layers: int = 2,
        d_model: int = 128,
        heads: int = 8,
        d_ff: int = 512,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        rel_pos_buckets: int = 10,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.heads = heads
        self.rel_pos_buckets = rel_pos_buckets

        self.u = nn.Parameter(torch.randn(d_model) * 0.02)
        self.v = nn.Parameter(torch.randn(d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                GraphAttnLayer(
                    d_model=d_model,
                    heads=heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    rel_pos_buckets=rel_pos_buckets,
                    u=self.u,
                    v=self.v,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        node_seq: torch.Tensor,
        lengths: torch.Tensor,
        distances: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encode padded atom node sequences of shape (B, max_atoms, d_model)."""
        max_len = node_seq.size(1)
        pad_mask = ~sequence_mask(lengths, max_len).unsqueeze(1)  # (B, 1, max_len)

        out = node_seq
        attns: List[torch.Tensor] = []
        for layer in self.layers:
            out, layer_attn = layer(out, pad_mask=pad_mask, distances=distances)
            attns.append(layer_attn)

        out = self.final_norm(out)
        return out, attns
