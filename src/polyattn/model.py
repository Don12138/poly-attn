"""End-to-end PolyAttn architecture combining Weighted PolyGNN and Relative Graph Attention."""

from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from .attention import PolyAttnEncoder, compute_weighted_distance_matrix
from .layers import TargetBiasHead
from .polygnn import WeightedPolyGNNEncoder


class PolyAttnModel(nn.Module):
    """Two-stage polymer property prediction model:
    1. Local weighted message passing (`WeightedPolyGNNEncoder`) capturing bond & monomer stoichiometry.
    2. Global relative-distance multi-head self-attention (`PolyAttnEncoder`) capturing long-range
       interactions across polymer repeat units and providing atom-level attention maps.
    """

    def __init__(
        self,
        node_size: int,
        edge_size: int,
        hidden_dim: int = 128,
        mpn_depth: int = 3,
        ffn_capacity: int = 2,
        use_attention: bool = True,
        attn_layers: int = 2,
        attn_heads: int = 8,
        attn_ff_dim: int = 512,
        rel_pos_buckets: int = 10,
        dropout: float = 0.1,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
        target_mean: Optional[List[float]] = None,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.rel_pos_buckets = rel_pos_buckets
        self.activation = activation

        self.mpn = WeightedPolyGNNEncoder(
            node_size=node_size,
            edge_size=edge_size,
            readout_dim=hidden_dim,
            depth=mpn_depth,
            ffn_capacity=ffn_capacity,
            activation=activation,
            normalize_embedding=True,
        )

        self.attn_encoder = (
            PolyAttnEncoder(
                num_layers=attn_layers,
                d_model=hidden_dim,
                heads=attn_heads,
                d_ff=attn_ff_dim,
                dropout=dropout,
                attention_dropout=dropout,
                rel_pos_buckets=rel_pos_buckets,
            )
            if use_attention
            else None
        )

        self.head = TargetBiasHead(hidden_dim, target_mean=target_mean)

    def _build_batch_distances(self, data: Data, max_len: int, device: torch.device) -> torch.Tensor:
        if isinstance(data, Batch):
            graphs = data.to_data_list()
        else:
            graphs = [data]

        matrices = []
        for g in graphs:
            num_atoms = g.x.size(0)
            w_bonds = (
                g.w_bonds
                if hasattr(g, "w_bonds") and g.w_bonds is not None
                else torch.ones(g.edge_index.size(1), dtype=torch.float32)
            )
            matrices.append(
                compute_weighted_distance_matrix(
                    edge_index=g.edge_index,
                    w_bonds=w_bonds,
                    num_atoms=num_atoms,
                    max_len=max_len,
                    max_distance=self.rel_pos_buckets,
                )
            )
        return torch.stack(matrices, dim=0).to(device)

    def forward(
        self,
        data: Data,
        return_attns: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]]:
        device = data.x.device
        batch = (
            data.batch
            if hasattr(data, "batch") and data.batch is not None
            else torch.zeros(data.x.size(0), dtype=torch.long, device=device)
        )
        w_atoms = (
            data.w_atoms
            if hasattr(data, "w_atoms") and data.w_atoms is not None
            else torch.ones(data.x.size(0), dtype=data.x.dtype, device=device)
        )
        w_bonds = (
            data.w_bonds
            if hasattr(data, "w_bonds") and data.w_bonds is not None
            else torch.ones(data.edge_index.size(1), dtype=data.x.dtype, device=device)
        )

        node_emb = self.mpn.encode_nodes(
            data.x, data.edge_index, data.edge_attr, w_atoms, w_bonds
        )

        attns: List[torch.Tensor] = []
        dense_x, mask = to_dense_batch(node_emb, batch)
        lengths = mask.sum(dim=1)

        if self.use_attention and self.attn_encoder is not None:
            max_len = dense_x.size(1)
            distances = self._build_batch_distances(data, max_len=max_len, device=device)
            dense_out, attns = self.attn_encoder(dense_x, lengths=lengths, distances=distances)
            dense_weights, _ = to_dense_batch(w_atoms, batch)
            masked_weights = dense_weights * mask.float()
            denom = masked_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            graph_emb = (dense_out * masked_weights.unsqueeze(-1)).sum(dim=1) / denom
        else:
            graph_emb = self.mpn.pool_graph(node_emb, batch, w_atoms=w_atoms)

        pred = self.head(self.activation(graph_emb))
        pred = pred.squeeze(-1) if pred.size(-1) == 1 else pred

        if return_attns:
            return pred, attns, lengths
        return pred
