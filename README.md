# DvM: Differentiation-via-Manifold
## Memory-Efficient Gradient Computation for Riemannian Spiking Neural Networks

[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/edfly/DvM)

This repository contains the source code, experimental scripts, and results for the paper **"Differentiation-via-Manifold: Memory-Efficient Gradient Computation for Riemannian Spiking Neural Networks"**.

### Paper

- **`DvM_Paper.tex`** — LaTeX source (Neural Networks template).
- **`DvM_Paper.pdf`** — Compiled paper (may be regenerated from source).
- **`DvM_Paper.abs`** — Abstract file for submission systems.

### Code Structure

The implementation is organized into two modules:

#### Core model (`spikergnn/`)

These files reproduce the full **SpikeRPGNN** architecture used in the paper:

```
config.py          # SpikeRPGNNConfig and experiment configuration
model.py           # SpikeRPGNN: MSPE → STMP → FPC → GDC
mspe.py            # Manifold spike positional encoding
stmp.py            # Spatio-temporal message passing with DvM support
fpc.py             # Fréchet prototype constructor
gdc.py             # Geodesic distance classifier
rgc.py             # Riemannian graph convolution (GIN + exp/log maps)
neurons.py         # ManifoldLIFNeuron with ATan/Sigmoid surrogate
dvm.py             # DvM integration: DvMFunction + PerStepMetricCorrection
train.py           # Episodic/meta-training loop
ablation.py        # Six ablation configurations
manifolds.py       # Poincaré ball utilities
statistics.py      # Result aggregation and confidence intervals
tables.py          # LaTeX table generation
run_experiment.py  # Single-experiment runner
```

#### Experiments and validation (`DvM/`)

```
run_final_matrix.py            # 6-config × 3-run experiment matrix on TU datasets
run_complete_experiments.py    # Extended comparison with MSG baselines
run_fix_and_baselines.py       # Baseline repair and ablation runs
run_benchmark.py               # Gradient-fidelity benchmark
benchmark_error_vs_T.py        # Error-vs-sequence-length analysis
benchmark_scaling.py           # Computational scaling benchmark
four_stage_validation.py       # Four-stage validation on MUTAG/PROTEINS/ENZYMES
comprehensive_validation.py    # Gradient/geometric/robustness diagnostics
run_arxiv_validation.py        # Four-stage validation on ogbn-arxiv (169K nodes)
validate_arxiv_scale.py        # Scaling analysis on ogbn-arxiv
validate_ogbn_arxiv.py         # Alternative ogbn-arxiv validation
/download_arxiv.py             # ogbn-arxiv data downloader
train_gnn_dvm.py               # Standard GNN training with DvM
train_gnn_dvm_all.py           # Multi-dataset GNN training
generate_figures.py            # Plot generation for the paper
实验方案.txt                    # Experimental plan (Chinese)
```

### Results

```
final_results.json             # Complete TU-dataset experiment matrix
complete_results.json          # Baseline comparison results
four_stage_results.json        # Four-stage validation on TU datasets
arxiv_validation_results.json  # ogbn-arxiv four-stage validation
final_run.log                  # Experiment matrix log
arxiv_run.log                  # ogbn-arxiv validation log
```

### Quick Start

```bash
# Install dependencies
pip install torch torch-geometric torch-sparse torch-scatter ogb

# Run gradient-fidelity benchmark
python run_benchmark.py

# Run TU-dataset experiment matrix (6 configs × 3 runs × 50 epochs)
python run_final_matrix.py

# Run four-stage validation on molecular graphs
python four_stage_validation.py

# Run ogbn-arxiv validation (data will be downloaded automatically)
python run_arxiv_validation.py
```

### Key Results

| Configuration | MUTAG Accuracy |
|---|---|
| DvM M=8 truncated | **80.7%** |
| Full BPTT | 80.1% |
| No metric correction | 78.5% |

- **Gradient fidelity**: cosine similarity = 1.0000 (DvM) on ogbn-arxiv.
- **Memory scaling**: `O(M)` confirmed — stored states plateau at `M+1 = 9` for `T ≥ 8`, a **14×** reduction at `T = 128` on 169K-node ogbn-arxiv.
- **Error bound**: `ε(T,M) ≤ C(1 − ρ^{T−M})` validated (Theorem 1).
- **Data-dependent metric correction**: when embeddings concentrate near the Poincaré origin (`λ ≈ 2`), Riemannian and Euclidean gradients coincide, naturally minimizing correction overhead.

### Data

See `data/README.md` for dataset download instructions. TU datasets are fetched automatically by PyTorch Geometric; ogbn-arxiv can be downloaded via `download_arxiv.py` or automatically by the validation scripts.

### Citation

```bibtex
@article{jiang2025dvm,
  title={Differentiation-via-Manifold: Memory-Efficient Gradient Computation for Riemannian Spiking Neural Networks},
  author={Jiang, Kehui},
  journal={Neural Networks},
  year={2025}
}
```
