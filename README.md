# PolyAttn

A PyTorch Geometric implementation of a **two-stage weighted Graph Neural Network with relative-distance multi-head self-attention** for homopolymer and copolymer property prediction, paired with atom-level attention visualization.

---

## Motivation & Approach

Standard molecular GNNs assume fixed unit-weight covalent bonds and local message passing, which misses two key properties of real polymers:

1. **Monomer stoichiometry & stochastic repeat-unit connectivity**: Copolymers combine multiple monomers in arbitrary molar ratios (`w_atoms`) linked through stochastic inter-unit edges (`w_bonds`).
2. **Long-range intra-chain and cross-monomer interactions**: Purely local message passing with depth 3–4 struggles to capture global electronic coupling across extended repeat units and donor–acceptor monomer pairs.

`PolyAttn` addresses both in two stages:

- **Stage 1 — Local Weighted Message Passing (`WeightedPolyGNNEncoder`)**: Modulates edge messages by `w_bonds` and node updates by `w_atoms` with residual skip connections across message-passing steps.
- **Stage 2 — Global Relative-Distance Attention (`PolyAttnEncoder`)**: Computes pairwise shortest-path distance matrices on reciprocal bond weights (`1 / w_bonds`) via Floyd–Warshall, encodes discrete distance buckets with sinusoidal relative positional embeddings, and applies Transformer-XL style multi-head attention (`a_c + b_d`) over atom representations before stoichiometry-weighted readout.

---

## Architecture

```mermaid
flowchart LR
    G["Polymer Graph (x, edge_attr, w_atoms, w_bonds)"] --> MPN["Stage 1: WeightedPolyGNNEncoder (Local Message Passing)"]
    G --> FW["Weighted Floyd-Warshall Distance Matrix (weight = 1 / w_bonds)"]

    MPN --> PAD["Dense Atom Batch (B, N_max, D)"]
    FW --> PE["Sinusoidal Relative Distance Encoding"]

    PAD --> ATTN["Stage 2: MultiHeadedRelAttention Stack (H heads, u/v biases)"]
    PE --> ATTN

    ATTN --> POOL["Stoichiometry-Weighted Pooling (w_atoms)"]
    POOL --> HEAD["Target-Mean Initialized Regression Head"]
    ATTN --> VIZ["Per-Head Atom Attention Maps (B, H, N, N)"]
```

---

## Atom-Level Attention Interpretability

Multi-head attention weights are aggregated across heads, clipped at `±2σ` to suppress outliers, centered around zero, and rendered onto 2D molecular structures via RDKit `SimilarityMaps` (`src/polyattn/visualize.py`). Green contours indicate positive attention contributions and purple dashed contours indicate negative relative contributions.

| Fluorinated Homopolymer Repeat Unit | Donor–Acceptor Copolymer Pair |
| :---: | :---: |
| ![Fluorinated homopolymer attention map](docs/assets/attn_fluoropolymer.png) | ![Copolymer attention map](docs/assets/attn_copolymer.png) |

<details>
<summary>Additional example: Aromatic polyester–ether repeat unit</summary>

![Aromatic polyester attention map](docs/assets/attn_polyester.png)

</details>

---

## Internal Ablation Benchmark

Evaluating the impact of appending the relative-distance attention encoder across three GNN backbones on internal polymer property regression experiments (5-fold / held-out split comparing base GNN vs. `+ Attn`):

| Backbone | Base RMSE ↓ | + Relative Attn RMSE ↓ | RMSE Change | Base R² ↑ | + Relative Attn R² ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PolyGNN** | 0.525 | **0.435** | -17.1% | 0.857 | **0.901** |
| **GIN** | 0.674 | **0.503** | -25.4% | 0.714 | **0.803** |
| **GCN** | 0.652 | **0.529** | -18.9% | 0.662 | **0.746** |

> Note: Benchmark numbers reflect internal experimental runs on polymer property datasets that are not redistributed in this repository. Use `--mode synthetic` below to verify the full training, evaluation, and attention pipeline locally on CPU without external data files.

---

## Quick Start

### 1. Install Dependencies

Core training, Graphormer baseline, and unit tests require Python 3.9+ with PyTorch, PyTorch Geometric, NumPy, and NetworkX:

```bash
pip install -r requirements.txt
```

Optional packages for raw SMILES featurization and 2D RDKit contour plots:

```bash
pip install rdkit matplotlib pandas
```

### 2. Run Self-Contained Smoke Training (CPU)

Train `PolyAttn` end-to-end on synthetic weighted copolymer graphs (runs in a few seconds on CPU):

```bash
python scripts/train.py --mode synthetic --model polyattn --epochs 5 --batch-size 8 --device cpu
```

Compare against the local-only `WeightedPolyGNN` ablation or the `Graphormer` baseline:

```bash
python scripts/train.py --mode synthetic --model polygnn --epochs 5 --device cpu
python scripts/train.py --mode synthetic --model graphormer --epochs 5 --device cpu
```

### 3. Train on Preprocessed Polymer Datasets

If you have preprocessed `.pt` tensor bundles (`train.pt`, `val.pt`, `test.pt`):

```bash
python scripts/train.py \
  --mode preprocessed \
  --data-dir /path/to/preprocessed_dataset \
  --target-key ea \
  --model polyattn \
  --epochs 100 \
  --batch-size 64 \
  --save-dir ./checkpoints/polyattn_ea
```

See [examples/sample_polymers.csv](examples/sample_polymers.csv) for example homopolymer and copolymer SMILES inputs.

### 4. Run Automated Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Project Structure

```text
poly-attn/
├── src/polyattn/
│   ├── featurizer.py      # Polymer graph featurization, rule parser, PyG Dataset & synthetic demo data
│   ├── layers.py          # Geometric-width FFN blocks, Xavier+BN layers, target-mean output head
│   ├── polygnn.py         # WeightedPolyGNN local message passing (w_atoms & w_bonds)
│   ├── attention.py       # Weighted Floyd-Warshall distance matrix & MultiHeadedRelAttention
│   ├── model.py           # Unified PolyAttnModel with ablation switch & attention extraction
│   ├── graphormer.py      # Variable-size PyG Graphormer baseline
│   ├── optim.py           # NoamLR, CPU/GPU-safe MTAdam, metrics & deterministic seeding
│   └── visualize.py       # ±2σ clipped atom attention aggregation & RDKit SimilarityMap plotter
├── scripts/
│   └── train.py           # CLI for synthetic smoke runs and preprocessed dataset training
├── examples/
│   └── sample_polymers.csv # Public homopolymer & copolymer SMILES examples
├── docs/assets/           # Rendered atom-level multi-head attention heatmaps
├── tests/
│   └── test_polyattn.py   # Unit and end-to-end CLI smoke tests
└── .github/workflows/
    └── ci.yml             # Automated CPU test workflow
```

---

## Custom Contributions & Acknowledgments

This repository builds on several open-source polymer informatics and graph transformer codebases:

- **Weighted Polymer Graph Representation**: Monomer fraction weighting (`w_atoms`), stochastic inter-unit edges (`w_bonds`), and polymer connection rule parsing are adapted from [coleygroup/polymer-chemprop](https://github.com/coleygroup/polymer-chemprop) (Aldeghi & Coley, *Chem. Sci.*, 2022).
- **PolyGNN Backbone**: Core geometric-width FFN blocks and residual message-passing structure are adapted from Ramprasad Group's PolyGNN implementation ([rishigurnani/polygnn-ls](https://github.com/rishigurnani/polygnn-ls), Gurnani et al., *Chem. Mater.*, 2022).
- **Relative Graph-Distance Attention & Training Scaffold**: Sinusoidal relative distance encodings (`MultiHeadedRelAttention`) and training argument structure draw inspiration from [coleygroup/Graph2SMILES](https://github.com/coleygroup/Graph2SMILES) (Tu & Coley, *JCIM*, 2022).
- **Graphormer PyG Baseline**: Adapted from [leffff/graphormer-pyg](https://github.com/leffff/graphormer-pyg).
- **Multi-Task Optimization**: `MTAdam` is adapted from [ItzikMalkiel/MTAdam](https://github.com/ItzikMalkiel/MTAdam).

**Custom additions in this project**:
- Integrated `w_atoms` / `w_bonds` stoichiometry weighting directly into PolyGNN message and update equations.
- Connected weighted local GNN embeddings to relative-distance multi-head self-attention driven by reciprocal bond-weight shortest paths (`1 / w_bonds`), with clean toggling for ablation studies.
- Implemented cross-platform atom-level attention aggregation (`±2σ` clipping) and RDKit contour visualization across homopolymers and copolymers.
- Removed hardcoded cluster paths, fixed CPU/GPU compatibility in `MTAdam` and variable-batch pooling in `Graphormer`, and added synthetic benchmarks, unit tests, and CI.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
