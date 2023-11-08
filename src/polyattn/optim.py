"""Training utilities, schedulers, and multi-task optimization helpers.

`NoamLR` is adapted from `tugstugi/pytorch-saltnet`; `MTAdam` is adapted from
`ItzikMalkiel/MTAdam` with device-agnostic tensor allocation (CPU and CUDA).
"""

import math
import random
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import _LRScheduler
from torch.optim.optimizer import Optimizer


def param_count(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_norm(model: nn.Module) -> float:
    """Compute global L2 norm of model parameters."""
    return math.sqrt(sum(p.detach().norm().item() ** 2 for p in model.parameters()))


def grad_norm(model: nn.Module) -> float:
    """Compute global L2 norm of parameter gradients."""
    return math.sqrt(
        sum(p.grad.detach().norm().item() ** 2 for p in model.parameters() if p.grad is not None)
    )


def get_lr(optimizer: Optimizer) -> float:
    """Return learning rate from the first parameter group."""
    return float(optimizer.param_groups[0]["lr"])


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, and R^2 for regression predictions."""
    y_t = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    diff = y_t - y_p
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


class NoamLR(_LRScheduler):
    """Transformer Noam learning-rate schedule with linear warmup and inverse-sqrt decay."""

    def __init__(self, optimizer: Optimizer, model_size: int, warmup_steps: int, last_epoch: int = -1):
        self.model_size = model_size
        self.warmup_steps = max(1, warmup_steps)
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> List[float]:
        step = max(1, self._step_count)
        scale = (self.model_size ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return [base_lr * scale for base_lr in self.base_lrs]


class MTAdam(Optimizer):
    """Multi-Term Adam (MTAdam) optimizer for balancing multiple loss terms.

    Adapted from `ItzikMalkiel/MTAdam` with device-safe norm buffers so both CPU
    and GPU execution work identically.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.9),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
        super().__init__(params, defaults)
        self.training_step = 0

    def step(
        self,
        loss_array: List[torch.Tensor],
        ranks: Optional[List[float]] = None,
        closure=None,
    ):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if ranks is None:
            ranks = [1.0] * len(loss_array)
        self._update_weights(loss_array, ranks)
        return loss

    def _update_weights(self, loss_array: List[torch.Tensor], ranks: List[float]) -> None:
        num_losses = len(loss_array)
        for loss_idx, loss_term in enumerate(loss_array):
            loss_term.backward(retain_graph=(loss_idx < num_losses - 1))
            with torch.no_grad():
                for group in self.param_groups:
                    beta1, beta2, beta3 = group["betas"]
                    amsgrad = group["amsgrad"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        if p.grad.is_sparse:
                            raise RuntimeError("MTAdam does not support sparse gradients.")

                        state = self.state[p]
                        if len(state) == 0:
                            state["step"] = 1
                            state["norms"] = [torch.ones(1, device=p.device) for _ in range(num_losses)]
                            for j in range(num_losses):
                                state[f"exp_avg_{j}"] = torch.zeros_like(p.data)
                                state[f"exp_avg_sq_{j}"] = torch.zeros_like(p.data)
                                if amsgrad:
                                    state[f"max_exp_avg_sq_{j}"] = torch.zeros_like(p.data)

                        grad = p.grad.detach().clone()
                        norms = state["norms"]
                        if state["step"] == 1:
                            norms[loss_idx] = torch.norm(grad)
                        else:
                            norms[loss_idx] = norms[loss_idx] * beta3 + (1.0 - beta3) * torch.norm(grad)

                        if norms[loss_idx] > 1e-10:
                            for anchor_idx in range(num_losses):
                                if norms[anchor_idx] > 1e-10:
                                    grad = ranks[loss_idx] * norms[anchor_idx] * grad / norms[loss_idx]
                                    break

                        if group["weight_decay"] != 0.0:
                            grad = grad.add(p.data, alpha=group["weight_decay"])

                        exp_avg = state[f"exp_avg_{loss_idx}"]
                        exp_avg_sq = state[f"exp_avg_sq_{loss_idx}"]
                        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                        bias_c1 = 1.0 - (beta1 ** state["step"])
                        bias_c2 = 1.0 - (beta2 ** state["step"])
                        if amsgrad:
                            max_sq = state[f"max_exp_avg_sq_{loss_idx}"]
                            torch.max(max_sq, exp_avg_sq, out=max_sq)
                            denom = (max_sq.sqrt() / math.sqrt(bias_c2)).add_(group["eps"])
                        else:
                            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(group["eps"])

                        step_size = group["lr"] / bias_c1
                        if loss_idx == 0:
                            state["_buf_exp_avg"] = [exp_avg]
                            state["_buf_denom"] = [denom]
                            state["_buf_step_size"] = [step_size]
                        else:
                            state["_buf_exp_avg"].append(exp_avg)
                            state["_buf_denom"].append(denom)
                            state["_buf_step_size"].append(step_size)

                        if loss_idx == num_losses - 1:
                            state["step"] += 1

                        p.grad.detach_()
                        p.grad.zero_()

        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    state = self.state[p]
                    if "_buf_exp_avg" not in state:
                        continue
                    max_denom = state["_buf_denom"][0]
                    for idx in range(1, len(state["_buf_denom"])):
                        max_denom = torch.max(max_denom, state["_buf_denom"][idx])
                    update = torch.zeros_like(p.data)
                    for idx in range(len(state["_buf_exp_avg"])):
                        update += -state["_buf_step_size"][idx] * (state["_buf_exp_avg"][idx] / max_denom)
                    p.data.add_(update)
                    del state["_buf_exp_avg"], state["_buf_denom"], state["_buf_step_size"]

        self.training_step += 1
