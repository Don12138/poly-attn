"""Polymer graph featurization, PyG dataset loader, and synthetic demo generator.

Polymer ensemble graph construction (stochastic inter-monomer edges and monomer
stoichiometry weights) is adapted from Coley Group's `polymer-chemprop` (Aldeghi & Coley, 2022).
RDKit is imported lazily so core model training and synthetic benchmarks work without RDKit.
"""

from collections import Counter
from copy import deepcopy
import os
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch_geometric.data import Data, Dataset

try:
    from rdkit import Chem
    HAS_RDKIT = True
except ImportError:
    Chem = None
    HAS_RDKIT = False


def _require_rdkit() -> None:
    if not HAS_RDKIT:
        raise ImportError(
            "RDKit is required for SMILES featurization. Install via `pip install rdkit`."
        )


def onek_encoding_unk(value: int, choices: Sequence[int]) -> List[int]:
    """One-hot encode `value` over `choices` with an extra bucket for unknown entries."""
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding


def make_mol(smiles: str, keep_h: bool = False, add_h: bool = False):
    """Build an RDKit molecule from a SMILES string."""
    _require_rdkit()
    if keep_h:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_ADJUSTHS,
        )
    else:
        mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")
    if add_h:
        mol = Chem.AddHs(mol)
    return mol


def make_polymer_mol(
    smiles: str,
    fragment_weights: Sequence[Union[float, str]],
    keep_h: bool = False,
    add_h: bool = False,
):
    """Build a combined RDKit molecule for multi-monomer polymers with fragment weights."""
    _require_rdkit()
    fragments = smiles.split(".")
    if len(fragment_weights) != len(fragments):
        raise ValueError(
            f"Number of monomers ({len(fragments)}) does not match number of weights "
            f"({len(fragment_weights)})."
        )
    mols = []
    for frag, weight in zip(fragments, fragment_weights):
        mol = make_mol(frag, keep_h=keep_h, add_h=add_h)
        for atom in mol.GetAtoms():
            atom.SetDoubleProp("w_frag", float(weight))
        mols.append(mol)

    combined = mols.pop(0)
    for other in mols:
        combined = Chem.CombineMols(combined, other)
    return combined


def parse_polymer_rules(rules: List[str]) -> Tuple[List[Tuple[str, str, float, float]], float]:
    """Parse stochastic inter-monomer edge rules (`r1-r2:w12:w21`) and optional degree `~Xn`."""
    polymer_info: List[Tuple[str, str, float, float]] = []
    counter: Counter = Counter()
    cleaned_rules = list(rules)

    if cleaned_rules and "~" in cleaned_rules[-1]:
        xn = float(cleaned_rules[-1].split("~")[1])
        cleaned_rules[-1] = cleaned_rules[-1].split("~")[0]
    else:
        xn = 1.0

    for rule in cleaned_rules:
        if not rule:
            continue
        parts = rule.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid polymer connection rule: {rule!r}")
        idx1, idx2 = parts[0].split("-")
        w12, w21 = float(parts[1]), float(parts[2])
        polymer_info.append((idx1, idx2, w12, w21))
        counter[idx1] += w21
        counter[idx2] += w12

    for key, total in counter.items():
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"Incoming stochastic edge weights must sum to 1.0; got {total:.4f} for [*:{key}]."
            )

    return polymer_info, 1.0 + float(np.log10(xn))


def _atom_features(atom) -> List[float]:
    hybridizations = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    return (
        onek_encoding_unk(atom.GetAtomicNum() - 1, list(range(100)))
        + onek_encoding_unk(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
        + onek_encoding_unk(atom.GetFormalCharge(), [-1, -2, 1, 2, 0])
        + onek_encoding_unk(int(atom.GetChiralTag()), [0, 1, 2, 3])
        + onek_encoding_unk(int(atom.GetTotalNumHs()), [0, 1, 2, 3, 4])
        + onek_encoding_unk(int(atom.GetHybridization()), [int(h) for h in hybridizations])
        + [1.0 if atom.GetIsAromatic() else 0.0]
        + [atom.GetMass() * 0.01]
    )


def _bond_features(bond) -> List[float]:
    bt = bond.GetBondType()
    feats = [
        0.0,
        float(bt == Chem.rdchem.BondType.SINGLE),
        float(bt == Chem.rdchem.BondType.DOUBLE),
        float(bt == Chem.rdchem.BondType.TRIPLE),
        float(bt == Chem.rdchem.BondType.AROMATIC),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]
    feats.extend(onek_encoding_unk(int(bond.GetStereo()), list(range(6))))
    return feats


def smiles_to_pyg_data(
    smiles: str,
    target: Optional[float] = None,
    atom_weights: Optional[Sequence[float]] = None,
) -> Data:
    """Convert a homopolymer/molecule SMILES string into a PyG `Data` graph."""
    _require_rdkit()
    mol = make_mol(smiles)
    n_atoms = mol.GetNumAtoms()
    f_atoms = [_atom_features(atom) for atom in mol.GetAtoms()]
    w_atoms = list(atom_weights) if atom_weights is not None else [1.0] * n_atoms

    edge_src: List[int] = []
    edge_dst: List[int] = []
    f_bonds: List[List[float]] = []
    w_bonds: List[float] = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        edge_src.extend([u, v])
        edge_dst.extend([v, u])
        f_bonds.append(f_atoms[u] + bf)
        f_bonds.append(f_atoms[v] + bf)
        w_bonds.extend([1.0, 1.0])

    data = Data(
        x=torch.tensor(f_atoms, dtype=torch.float32),
        edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long),
        edge_attr=torch.tensor(f_bonds, dtype=torch.float32),
        w_atoms=torch.tensor(w_atoms, dtype=torch.float32),
        w_bonds=torch.tensor(w_bonds, dtype=torch.float32),
        smiles=smiles,
    )
    if target is not None:
        data.y = torch.tensor([float(target)], dtype=torch.float32)
    return data


def create_synthetic_polymer_dataset(
    num_samples: int = 32,
    node_dim: int = 32,
    edge_dim: int = 16,
    min_atoms: int = 6,
    max_atoms: int = 18,
    seed: int = 42,
) -> List[Data]:
    """Generate a reproducible synthetic polymer graph dataset for CPU smoke tests and demos.

    Each graph mimics a weighted copolymer repeat unit with ring/chain edges, monomer
    stoichiometry weights (`w_atoms`), stochastic inter-unit bond weights (`w_bonds`),
    and a smooth regression target derived from weighted node statistics.
    """
    rng = np.random.default_rng(seed)
    dataset: List[Data] = []
    proj_weights = rng.normal(0.0, 0.5, size=(node_dim,))

    for _ in range(num_samples):
        n_atoms = int(rng.integers(min_atoms, max_atoms + 1))
        x = rng.normal(0.0, 1.0, size=(n_atoms, node_dim)).astype(np.float32)

        # Simulate two-monomer stoichiometry fractions summing to 1.0
        split = max(2, n_atoms // 2)
        frac_a = float(rng.uniform(0.25, 0.75))
        frac_b = 1.0 - frac_a
        w_atoms = np.array([frac_a] * split + [frac_b] * (n_atoms - split), dtype=np.float32)

        edge_src: List[int] = []
        edge_dst: List[int] = []
        w_bonds: List[float] = []

        # Backbone chain bonds (weight 1.0)
        for u in range(n_atoms - 1):
            w = 1.0 if (u != split - 1) else float(rng.uniform(0.3, 0.8))
            edge_src.extend([u, u + 1])
            edge_dst.extend([u + 1, u])
            w_bonds.extend([w, w])

        # Periodic repeat-unit closure bond (stochastic weight in [0.25, 0.75])
        w_closure = float(rng.uniform(0.25, 0.75))
        edge_src.extend([n_atoms - 1, 0])
        edge_dst.extend([0, n_atoms - 1])
        w_bonds.extend([w_closure, w_closure])

        n_edges = len(edge_src)
        edge_attr = rng.normal(0.0, 1.0, size=(n_edges, edge_dim)).astype(np.float32)

        # Smooth deterministic synthetic property (e.g., EA / band gap proxy)
        weighted_mean = (x * w_atoms[:, None]).sum(axis=0) / w_atoms.sum()
        target = float(np.dot(weighted_mean, proj_weights) + 2.5 + 0.1 * w_closure)

        dataset.append(
            Data(
                x=torch.from_numpy(x),
                edge_index=torch.tensor([edge_src, edge_dst], dtype=torch.long),
                edge_attr=torch.from_numpy(edge_attr),
                w_atoms=torch.from_numpy(w_atoms),
                w_bonds=torch.tensor(w_bonds, dtype=torch.float32),
                y=torch.tensor([target], dtype=torch.float32),
            )
        )

    return dataset


class PreprocessedPolymerDataset(Dataset):
    """PyG Dataset loading preprocessed `.pt` polymer tensor bundles (`train.pt` / `val.pt` / `test.pt`)."""

    def __init__(self, root: str, phase: str = "train", target_key: str = "ea"):
        if phase not in ("train", "val", "test"):
            raise ValueError(f"phase must be one of 'train', 'val', 'test'; got {phase!r}")
        self.phase = phase
        self.target_key = target_key
        self._items: List[Data] = []
        super().__init__(root)
        self._load_bundle(os.path.join(root, f"{phase}.pt"))

    @property
    def raw_file_names(self) -> List[str]:
        return [f"{self.phase}.pt"]

    @property
    def processed_file_names(self) -> List[str]:
        return []

    def _load_bundle(self, bundle_path: str) -> None:
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(f"Preprocessed polymer bundle not found: {bundle_path}")

        (
            f_atoms,
            f_bonds,
            w_atoms,
            w_bonds,
            _a2b,
            b2a,
            b2revb,
            a_scope,
            b_scope,
            _a2a,
            _b2b,
            ea,
            ip,
        ) = torch.load(bundle_path, map_location="cpu")

        for idx, (a_sc, b_sc) in enumerate(zip(a_scope, b_scope)):
            a_start, a_len = int(a_sc[0]), int(a_sc[1])
            b_start, b_len = int(b_sc[0]), int(b_sc[1])

            b2a_i = b2a[b_start : b_start + b_len]
            b2revb_i = b2revb[b_start : b_start + b_len]
            src = [int(b2a_i[i].item()) - a_start for i in range(b_len)]
            dst = [int(b2a_i[int(b2revb_i[i].item()) - b_start].item()) - a_start for i in range(b_len)]

            target_val = ea[idx] if self.target_key == "ea" else ip[idx]
            self._items.append(
                Data(
                    x=f_atoms[a_start : a_start + a_len],
                    edge_index=torch.tensor([src, dst], dtype=torch.long),
                    edge_attr=f_bonds[b_start : b_start + b_len],
                    w_atoms=w_atoms[a_start : a_start + a_len],
                    w_bonds=w_bonds[b_start : b_start + b_len],
                    y=target_val.view(1).float(),
                    ea=ea[idx],
                    ip=ip[idx],
                )
            )

    def len(self) -> int:
        return len(self._items)

    def get(self, idx: int) -> Data:
        return self._items[idx]
