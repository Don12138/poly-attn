"""Weighted Polymer Graph Neural Network (PolyGNN) message-passing backbone.

Extends PolyGNN message passing with per-atom monomer stoichiometry weights (`w_atoms`)
and stochastic inter-unit bond weights (`w_bonds`) for copolymer ensembles.
"""

from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pnn
from torch_geometric.data import Data
from torch_geometric.utils import scatter

from .layers import FeedForwardBlock, HiddenXavierBN, TargetBiasHead


class WeightedPolyGNNBlock(pnn.MessagePassing):
    """Message-passing layer modulated by stochastic bond and monomer atom weights."""

    def __init__(
        self,
        node_size: int,
        edge_mapper: nn.Module,
        ffn_capacity: int = 2,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
    ):
        super().__init__(aggr="add", node_dim=0)
        self.node_size = node_size
        self.edge_mapper = edge_mapper
        self.node_transform = FeedForwardBlock(
            node_size, node_size, ffn_capacity=ffn_capacity, activation=activation
        )
        self.update_net = FeedForwardBlock(
            (node_size * 2) + edge_mapper.input_dim,
            node_size,
            ffn_capacity=ffn_capacity,
            activation=activation,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        w_atoms: torch.Tensor,
        w_bonds: torch.Tensor,
    ) -> torch.Tensor:
        return self.propagate(
            edge_index=edge_index,
            x=x,
            edge_attr=edge_attr,
            w_atoms=w_atoms,
            w_bonds=w_bonds,
        )

    def message(
        self,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor,
        w_bonds: torch.Tensor,
    ) -> torch.Tensor:
        m_j = self.node_transform(x_j)
        m_ij = self.edge_mapper(edge_attr)
        return torch.mul(w_bonds.unsqueeze(1), torch.cat((m_j, m_ij), dim=1))

    def update(
        self,
        aggr_out: torch.Tensor,
        x: torch.Tensor,
        w_atoms: torch.Tensor,
    ) -> torch.Tensor:
        combined = F.elu(torch.cat((aggr_out, x), dim=1))
        return torch.mul(self.update_net(combined), w_atoms.unsqueeze(1))


class WeightedPolyGNNEncoder(nn.Module):
    """Multi-step weighted message-passing encoder producing node and graph embeddings."""

    def __init__(
        self,
        node_size: int,
        edge_size: int,
        readout_dim: int = 128,
        depth: int = 3,
        ffn_capacity: int = 2,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
        normalize_embedding: bool = True,
    ):
        super().__init__()
        self.node_size = node_size
        self.edge_size = edge_size
        self.readout_dim = readout_dim
        self.depth = depth
        self.normalize_embedding = normalize_embedding

        self.edge_mapper = FeedForwardBlock(
            edge_size, edge_size, ffn_capacity=ffn_capacity, activation=activation
        )
        self.mp_layer = WeightedPolyGNNBlock(
            node_size=node_size,
            edge_mapper=self.edge_mapper,
            ffn_capacity=ffn_capacity,
            activation=activation,
        )
        self.readout_proj = HiddenXavierBN(
            size_in=node_size,
            size_out=readout_dim,
            activation=activation,
        )

    def encode_nodes(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        w_atoms: torch.Tensor,
        w_bonds: torch.Tensor,
    ) -> torch.Tensor:
        """Return contextualized per-atom node embeddings of shape (N, readout_dim)."""
        x_init = x.clone().detach()
        last_x = None
        last_last_x = None

        for step in range(self.depth):
            if step < 2:
                x = self.mp_layer(x, edge_index, edge_attr, w_atoms, w_bonds)
            else:
                x = self.mp_layer(last_last_x + x, edge_index, edge_attr, w_atoms, w_bonds)
            if step > 0:
                last_last_x = last_x
            last_x = x

        return self.readout_proj(x + x_init)

    def pool_graph(
        self,
        node_embeddings: torch.Tensor,
        batch: torch.Tensor,
        w_atoms: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool per-atom representations into per-polymer graph embeddings."""
        if w_atoms is not None and self.normalize_embedding:
            weighted = node_embeddings * w_atoms.unsqueeze(1)
            summed = scatter(weighted, batch, dim=0, reduce="sum")
            weight_sum = scatter(w_atoms, batch, dim=0, reduce="sum").clamp(min=1e-8)
            return summed / weight_sum.unsqueeze(1)
        reduce = "mean" if self.normalize_embedding else "sum"
        return scatter(node_embeddings, batch, dim=0, reduce=reduce)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        w_atoms: torch.Tensor,
        w_bonds: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        node_emb = self.encode_nodes(x, edge_index, edge_attr, w_atoms, w_bonds)
        return self.pool_graph(node_emb, batch, w_atoms=w_atoms)


class WeightedPolyGNN(nn.Module):
    """Standalone weighted PolyGNN baseline for polymer property regression."""

    def __init__(
        self,
        node_size: int,
        edge_size: int,
        readout_dim: int = 128,
        depth: int = 3,
        ffn_capacity: int = 2,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
        normalize_embedding: bool = True,
        target_mean: Optional[List[float]] = None,
    ):
        super().__init__()
        self.encoder = WeightedPolyGNNEncoder(
            node_size=node_size,
            edge_size=edge_size,
            readout_dim=readout_dim,
            depth=depth,
            ffn_capacity=ffn_capacity,
            activation=activation,
            normalize_embedding=normalize_embedding,
        )
        self.activation = activation
        self.head = TargetBiasHead(readout_dim, target_mean=target_mean)

    def forward(self, data: Data) -> torch.Tensor:
        batch = (
            data.batch
            if hasattr(data, "batch") and data.batch is not None
            else torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        )
        w_atoms = (
            data.w_atoms
            if hasattr(data, "w_atoms") and data.w_atoms is not None
            else torch.ones(data.x.size(0), dtype=data.x.dtype, device=data.x.device)
        )
        w_bonds = (
            data.w_bonds
            if hasattr(data, "w_bonds") and data.w_bonds is not None
            else torch.ones(data.edge_index.size(1), dtype=data.x.dtype, device=data.x.device)
        )
        graph_emb = self.encoder(data.x, data.edge_index, data.edge_attr, w_atoms, w_bonds, batch)
        out = self.head(self.activation(graph_emb))
        return out.squeeze(-1) if out.size(-1) == 1 else out
