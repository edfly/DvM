# DvM: Differentiation-via-Manifold
## Memory-Efficient Gradient Computation for Riemannian Spiking Neural Networks

[![arXiv](https://img.shields.io/badge/arXiv-preprint-blue)](https://arxiv.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Code](https://img.shields.io/badge/Code-GitHub-black)](https://github.com/edfly)

### Paper

**DvM_Paper.pdf** — The complete paper describing the DvM mechanism, Theorem 1 (Gradient Error Bound), and empirical validation.

### Code Structure

```
DvM/
├── DvM_Paper.tex           # Paper source (Neural Networks template)
├── dvm_core.py             # Core math: conformal factor, metric correction, RiemannianPullbackFunction
├── dvm_step.py             # Correct per-step DvM (DvMStep + TruncatedDvMWrapper)
├── dvm_full.py             # DEPRECATED — kept for compute_gradient_fidelity()
└── run_benchmark.py        # Gradient fidelity benchmark

spikergnn/
├── dvm.py                  # Production DvM integration (DvMFunction + PerStepMetricCorrection)
└── config.py               # SpikeRPGNNConfig with DvM configuration

results/
├── final_results.json      # Complete experiment matrix results
└── complete_results.json   # Intermediate results
```

### Quick Start

```bash
pip install torch torch-geometric

# Run gradient fidelity benchmark
python DvM/run_benchmark.py

# Run full experiment matrix (MUTAG GNN, 6 configs × 3 runs × 50 epochs)
python DvM/run_final_matrix.py
```

### Key Results

| Configuration | Accuracy | 
|---|---|
| DvM M=8 truncated | **80.7%** |
| Full BPTT | 80.1% |
| No Correction | 78.5% |
| Proto-GNN (ANN) | 85.6% |

- **Gradient fidelity**: cos_sim=1.0000 (DvM) vs 0.5366 (No Correction)
- **Memory scaling**: O(M) confirmed — states plateau at M+1=9 for T≥8
- **Error bound**: ε→constant as T→∞ (Theorem 1 validated)

### Citation

```bibtex
@article{jiang2025dvm,
  title={Differentiation-via-Manifold: Memory-Efficient Gradient Computation for Riemannian Spiking Neural Networks},
  author={Jiang, Kehui},
  journal={Neural Networks},
  year={2025}
}
```
