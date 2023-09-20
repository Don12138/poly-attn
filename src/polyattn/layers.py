"""Core neural building blocks adapted from PolyGNN."""

from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_unit_sequence(input_dim: int, output_dim: int, n_hidden: int) -> List[int]:
    """Compute a smooth geometric sequence of layer widths from input_dim to output_dim.

    Examples:
        >>> get_unit_sequence(1, 1024, 4)
        [1, 4, 16, 64, 256, 1024]
        >>> get_unit_sequence(1024, 1, 4)
        [1024, 256, 64, 16, 4, 1]
    """
    reverse = False
    if input_dim > output_dim:
        reverse = True
        input_dim, output_dim = output_dim, input_dim

    diff = abs(output_dim.bit_length() - input_dim.bit_length())
    increment = diff // (n_hidden + 1)

    sequence = [input_dim] + [0] * n_hidden + [output_dim]

    for idx in range(n_hidden // 2):
        sequence[idx + 1] = 2 ** (sequence[idx].bit_length() + increment - 1)
        sequence[-2 - idx] = 2 ** ((sequence[-1 - idx] - 1).bit_length() - increment)

    if n_hidden % 2 == 1:
        mid = n_hidden // 2
        sequence[mid + 1] = (sequence[mid] + sequence[mid + 2]) // 2

    if reverse:
        sequence.reverse()

    return sequence


class TargetBiasHead(nn.Module):
    """Linear prediction head with Xavier weight init and optional target-mean bias."""

    def __init__(self, size_in: int, target_mean: Optional[List[float]] = None):
        super().__init__()
        self.target_mean = [0.0] if target_mean is None else list(target_mean)
        self.size_in = size_in
        self.size_out = len(self.target_mean)

        self.linear = nn.Linear(self.size_in, self.size_out)
        nn.init.xavier_uniform_(self.linear.weight)
        with torch.no_grad():
            self.linear.bias.copy_(torch.tensor(self.target_mean, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class HiddenXavierBN(nn.Module):
    """Dense hidden layer with Xavier uniform initialization, normalization, and activation."""

    def __init__(
        self,
        size_in: int,
        size_out: int,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        self.size_in = size_in
        self.size_out = size_out
        self.linear = nn.Linear(size_in, size_out)
        nn.init.xavier_uniform_(self.linear.weight)
        self.norm = nn.BatchNorm1d(size_out) if use_batch_norm else nn.LayerNorm(size_out)
        self.use_batch_norm = use_batch_norm
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.linear(x)
        if self.use_batch_norm and h.size(0) > 1:
            h = self.norm(h)
        elif not self.use_batch_norm:
            h = self.norm(h)
        return self.activation(h)


class FeedForwardBlock(nn.Module):
    """Multi-layer feed-forward network whose hidden widths follow `get_unit_sequence`."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        ffn_capacity: int = 2,
        activation: Callable[[torch.Tensor], torch.Tensor] = F.leaky_relu,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.unit_sequence = get_unit_sequence(input_dim, output_dim, ffn_capacity)
        self.layers = nn.ModuleList(
            [
                HiddenXavierBN(
                    size_in=self.unit_sequence[idx],
                    size_out=self.unit_sequence[idx + 1],
                    activation=activation,
                    use_batch_norm=use_batch_norm,
                )
                for idx in range(len(self.unit_sequence) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
