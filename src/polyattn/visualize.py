"""Atom-level multi-head attention aggregation and molecular contour visualization."""

import hashlib
import os
import re
from typing import Tuple

import numpy as np
import torch


def sanitize_filename(label: str, max_len: int = 48) -> str:
    """Create a cross-platform safe filename (strips SMILES wildcards such as `*` and `/`)."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:8]
    if not safe:
        return f"mol_{digest}"
    return f"{safe[:max_len]}_{digest}"


def compute_atom_attention_scores(
    attention_weights: torch.Tensor,
    num_atoms: int,
    sigma_clip: float = 2.0,
) -> Tuple[np.ndarray, float, float]:
    """Aggregate an atom-by-atom attention matrix into centered, clipped per-atom scores.

    Args:
        attention_weights: Tensor of shape `(num_atoms, num_atoms)` or `(heads, num_atoms, num_atoms)`.
        num_atoms: Number of real (non-padded) atoms in the polymer repeat unit.
        sigma_clip: Number of standard deviations for outlier clipping before centering.
    Returns:
        centered_scores: 1D float array of shape `(num_atoms,)` centered around 0.
        lower_bound: Clipping lower threshold.
        upper_bound: Clipping upper threshold.
    """
    attn = attention_weights.detach().cpu().float()
    if attn.dim() == 3:
        attn = attn[:, :num_atoms, :num_atoms].sum(dim=0)
    elif attn.dim() == 2:
        attn = attn[:num_atoms, :num_atoms]
    else:
        raise ValueError(f"Expected 2D or 3D attention tensor, got shape {tuple(attn.shape)}")

    mean_weights = attn.numpy().mean(axis=0)
    mean_val = float(np.mean(mean_weights))
    std_val = float(np.std(mean_weights))
    lower = mean_val - sigma_clip * std_val
    upper = mean_val + sigma_clip * std_val
    clipped = np.clip(mean_weights, lower, upper)
    centered = clipped - float(np.nanmean(clipped))
    return centered, lower, upper


def visualize_atom_attention(
    viz_dir: str,
    smiles: str,
    num_atoms: int,
    attention_weights: torch.Tensor,
    prefix: str = "sum",
    dpi: int = 300,
) -> str:
    """Render an RDKit 2D SimilarityMap contour heatmap of atom-level attention scores."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import SimilarityMaps
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "RDKit and matplotlib are required to render 2D molecular attention maps."
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    os.makedirs(viz_dir, exist_ok=True)
    scores, _, _ = compute_atom_attention_scores(attention_weights, num_atoms=num_atoms)
    filename = f"{sanitize_filename(smiles)}_{prefix}.png"
    save_path = os.path.join(viz_dir, filename)

    fig = SimilarityMaps.GetSimilarityMapFromWeights(
        mol,
        scores.tolist(),
        alpha=0.3,
        size=(300, 300),
    )
    fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    return save_path
