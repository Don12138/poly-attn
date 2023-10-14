"""Graphormer PyTorch Geometric baseline adapted from `leffff/graphormer-pyg`.

Updated with masked inter-graph attention and variable-size graph pooling so batched
polymer graphs of arbitrary atom counts can be evaluated cleanly.
"""

from typing import Dict, List, Tuple

import networkx as nx
import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import degree, scatter
from torch_geometric.utils.convert import to_networkx


def _bfs_source_to_all(
    graph: nx.Graph,
    source: int,
    cutoff: int = None,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    edges = {edge: i for i, edge in enumerate(graph.edges())}
    level = 0
    nextlevel = {source: 1}
    node_paths = {source: [source]}
    edge_paths = {source: []}

    while nextlevel:
        thislevel = nextlevel
        nextlevel = {}
        for v in thislevel:
            for w in graph[v]:
                if w not in node_paths:
                    node_paths[w] = node_paths[v] + [w]
                    edge_paths[w] = edge_paths[v] + [edges[tuple(node_paths[w][-2:])]]
                    nextlevel[w] = 1
        level += 1
        if cutoff is not None and cutoff <= level:
            break
    return node_paths, edge_paths


def _all_pairs_shortest_path(
    graph: nx.Graph,
) -> Tuple[Dict[int, Dict[int, List[int]]], Dict[int, Dict[int, List[int]]]]:
    paths = {n: _bfs_source_to_all(graph, n) for n in graph}
    return {n: paths[n][0] for n in paths}, {n: paths[n][1] for n in paths}


def shortest_path_distance(data: Data):
    """Compute all-pairs node and edge shortest paths for a single PyG `Data` graph."""
    graph = to_networkx(data)
    return _all_pairs_shortest_path(graph)


def batched_shortest_path_distance(batch_data: Batch):
    """Compute all-pairs node and edge shortest paths across a PyG `Batch`."""
    graphs = [to_networkx(sub) for sub in batch_data.to_data_list()]
    node_paths: Dict[int, Dict[int, List[int]]] = {}
    edge_paths: Dict[int, Dict[int, List[int]]] = {}
    node_shift = 0
    edge_shift = 0

    for g in graphs:
        n_nodes = g.number_of_nodes()
        n_edges = g.number_of_edges()
        relabeled = nx.relabel_nodes(g, {i: i + node_shift for i in range(n_nodes)})
        n_paths, e_paths = _all_pairs_shortest_path(relabeled)
        for src, targets in n_paths.items():
            node_paths[src] = targets
        for src, targets in e_paths.items():
            edge_paths[src] = {
                dst: [e_idx + edge_shift for e_idx in e_list]
                for dst, e_list in targets.items()
            }
        node_shift += n_nodes
        edge_shift += n_edges

    return node_paths, edge_paths


class CentralityEncoding(nn.Module):
    def __init__(self, max_in_degree: int, max_out_degree: int, node_dim: int):
        super().__init__()
        self.max_in_degree = max_in_degree
        self.max_out_degree = max_out_degree
        self.z_in = nn.Parameter(torch.randn(max_in_degree, node_dim) * 0.02)
        self.z_out = nn.Parameter(torch.randn(max_out_degree, node_dim) * 0.02)

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        num_nodes = x.size(0)
        in_deg = degree(index=edge_index[1], num_nodes=num_nodes).long().clamp(max=self.max_in_degree - 1)
        out_deg = degree(index=edge_index[0], num_nodes=num_nodes).long().clamp(max=self.max_out_degree - 1)
        return x + self.z_in[in_deg] + self.z_out[out_deg]


class SpatialEncoding(nn.Module):
    def __init__(self, max_path_distance: int):
        super().__init__()
        self.max_path_distance = max_path_distance
        self.b = nn.Parameter(torch.randn(max_path_distance) * 0.02)

    def forward(self, x: torch.Tensor, paths) -> torch.Tensor:
        device = self.b.device
        spatial_matrix = torch.zeros((x.size(0), x.size(0)), device=device)
        for src in paths:
            for dst in paths[src]:
                dist_idx = min(len(paths[src][dst]), self.max_path_distance) - 1
                spatial_matrix[src, dst] = self.b[dist_idx]
        return spatial_matrix


class EdgeEncoding(nn.Module):
    def __init__(self, edge_dim: int):
        super().__init__()
        self.edge_lin = nn.Linear(edge_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, edge_attr: torch.Tensor, edge_paths) -> torch.Tensor:
        device = edge_attr.device
        cij = torch.zeros((x.size(0), x.size(0)), device=device)
        edge_scores = self.edge_lin(edge_attr).squeeze(-1)
        for src in edge_paths:
            for dst, e_ids in edge_paths[src].items():
                if e_ids:
                    cij[src, dst] = edge_scores[e_ids].mean()
        return cij


class GraphormerAttentionHead(nn.Module):
    def __init__(self, dim_in: int, dim_q: int, dim_k: int, edge_dim: int):
        super().__init__()
        self.edge_encoding = EdgeEncoding(edge_dim)
        self.q = nn.Linear(dim_in, dim_q)
        self.k = nn.Linear(dim_in, dim_k)
        self.v = nn.Linear(dim_in, dim_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        edge_attr: torch.Tensor,
        b: torch.Tensor,
        edge_paths,
        ptr,
    ) -> torch.Tensor:
        n = query.size(0)
        batch_mask = torch.zeros((n, n), dtype=torch.bool, device=query.device)
        for i in range(len(ptr) - 1):
            batch_mask[ptr[i] : ptr[i + 1], ptr[i] : ptr[i + 1]] = True

        q = self.q(query)
        k = self.k(key)
        v = self.v(value)

        c = self.edge_encoding(q, edge_attr, edge_paths)
        attn_logits = (q.mm(k.transpose(0, 1)) / (q.size(-1) ** 0.5)) + b + c
        attn_logits = attn_logits.masked_fill(~batch_mask, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        return attn_weights.mm(v)


class GraphormerMultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, dim_in: int, dim_q: int, dim_k: int, edge_dim: int):
        super().__init__()
        self.heads = nn.ModuleList(
            [GraphormerAttentionHead(dim_in, dim_q, dim_k, edge_dim) for _ in range(num_heads)]
        )
        self.linear = nn.Linear(num_heads * dim_k, dim_in)

    def forward(self, x, edge_attr, b, edge_paths, ptr) -> torch.Tensor:
        return self.linear(
            torch.cat([head(x, x, x, edge_attr, b, edge_paths, ptr) for head in self.heads], dim=-1)
        )


class GraphormerEncoderLayer(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, n_heads: int):
        super().__init__()
        self.attention = GraphormerMultiHeadAttention(
            dim_in=node_dim,
            dim_k=node_dim // n_heads,
            dim_q=node_dim // n_heads,
            num_heads=n_heads,
            edge_dim=edge_dim,
        )
        self.ln_1 = nn.LayerNorm(node_dim)
        self.ln_2 = nn.LayerNorm(node_dim)
        self.ff = nn.Sequential(
            nn.Linear(node_dim, node_dim * 2),
            nn.GELU(),
            nn.Linear(node_dim * 2, node_dim),
        )

    def forward(self, x, edge_attr, b, edge_paths, ptr) -> torch.Tensor:
        x_prime = self.attention(self.ln_1(x), edge_attr, b, edge_paths, ptr) + x
        return self.ff(self.ln_2(x_prime)) + x_prime


class Graphormer(nn.Module):
    """Variable-size Graphormer baseline for molecular/polymer graph regression."""

    def __init__(
        self,
        num_layers: int,
        input_node_dim: int,
        node_dim: int,
        input_edge_dim: int,
        edge_dim: int,
        output_dim: int = 1,
        n_heads: int = 4,
        max_in_degree: int = 10,
        max_out_degree: int = 10,
        max_path_distance: int = 10,
    ):
        super().__init__()
        self.node_in_lin = nn.Linear(input_node_dim, node_dim)
        self.edge_in_lin = nn.Linear(input_edge_dim, edge_dim)
        self.centrality_encoding = CentralityEncoding(max_in_degree, max_out_degree, node_dim)
        self.spatial_encoding = SpatialEncoding(max_path_distance)
        self.layers = nn.ModuleList(
            [GraphormerEncoderLayer(node_dim, edge_dim, n_heads) for _ in range(num_layers)]
        )
        self.head = nn.Linear(node_dim, output_dim)

    def forward(self, data: Data) -> torch.Tensor:
        x = data.x.float()
        edge_index = data.edge_index.long()
        edge_attr = data.edge_attr.float()

        if isinstance(data, Batch):
            ptr = data.ptr.tolist()
            batch = data.batch
            node_paths, edge_paths = batched_shortest_path_distance(data)
        else:
            ptr = [0, x.size(0)]
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            node_paths, edge_paths = shortest_path_distance(data)

        x = self.node_in_lin(x)
        edge_attr = self.edge_in_lin(edge_attr)
        x = self.centrality_encoding(x, edge_index)
        b = self.spatial_encoding(x, node_paths)

        for layer in self.layers:
            x = layer(x, edge_attr, b, edge_paths, ptr)

        graph_emb = scatter(x, batch, dim=0, reduce="mean")
        out = self.head(graph_emb)
        return out.squeeze(-1) if out.size(-1) == 1 else out
