# FastRank: Fast Tensor Rank Approximation Based on Spectral Energy

**Konstantinos Bougiatiotis and Georgios Paliouras · AISTATS 2026**

[Paper (PMLR)](https://proceedings.mlr.press/v300/bougiatiotis26a.html) · [Poster](https://virtual.aistats.org/media/PosterPDFs/AISTATS%202026/13680.png) · [Citation](#citation)

FastRank estimates the canonical rank of a low-rank tensor without computing a CP decomposition. It sum-reduces the tensor to a matrix, computes its singular values, and uses cumulative spectral energy (CSE) to select a rank. This enables **1000× speedup** over competing methods, with improved estimation accuracy in synthetic and real-world data.

![FastRank pipeline: sum-reduce an N-dimensional tensor to a matrix, compute its singular values with SVD, threshold the cumulative spectral energy at its elbow, and extract a tensor rank estimate.](assets/fastrank-pipeline.png)

## Quick start

Clone the repository and install PyTorch; the core algorithm requires no other dependencies:

```bash
git clone https://github.com/kbogas/FastRank.git
cd FastRank
python -m pip install torch
```

Run this example from the repository root:

```python
import torch
from fastrank import fastrank_estimate

# Construct a noiseless 100 × 50 × 10 tensor with CP rank 3.
torch.manual_seed(42)
a, b, c = (torch.rand(n, 3) for n in (100, 50, 10))
tensor = torch.einsum("ir,jr,kr->ijk", a, b, c)

rank = fastrank_estimate(tensor, t=1.0)
print(rank)  # 3

# For noisy or real-world data, start with the default threshold.
rank = fastrank_estimate(tensor, t=0.95)
```

### Choosing a threshold

- **Noiseless data:** use `t=1.0`, which computes the numerical matrix rank after sum-reduction.
- **Real-world data:** start with `t=0.95` (the default).
- **Low-noise synthetic data:** the paper uses `t=0.9999`.

The threshold is a fraction, not a percentage. Its best value depends on the data and noise level; inspecting the CSE curve can help identify a suitable elbow.

By default, FastRank collapses the smallest mode of a 3D tensor. For higher-order tensors, it repeatedly collapses the smallest mode until a matrix remains. Pass a floating-point PyTorch tensor with at least three dimensions, and handle missing values before estimation.

**Scope:** FastRank is a low-rank approximation method, not an exact CP-rank solver. Its detectable rank is capped by the smaller of the two preserved matrix dimensions; cancellation or dependent factors can also cause underestimation.

## Reproducing the paper results

### Environment and data

The original experiments used **Python 3.9.18**. Install the pinned experimental dependencies in a separate environment:

```bash
python -m pip install -r requirements.txt
```

These are the original reproduction pins, rather than a requirement for using the core estimator on a current PyTorch installation.

Download the [experimental data from Figshare](https://figshare.com/s/94467837aa36c16d88e0) and extract them so the following paths exist:

```text
fastrank_exp_data/
├── synthetic_data/
│   ├── no_noise_300.h5
│   └── noise_300.h5
└── known_rank_tensors/
    ├── amino.npy
    ├── dorrit.npy
    ├── sugar.npy
    └── tongue.npy
```

The archive contains 300 noiseless synthetic tensors, 300 noisy synthetic tensors, and four known-rank datasets. The original known-rank datasets are also available from [UCPH Chemometrics](https://ucphchemometrics.com/datasets/).

### Experiments

Run these commands from the repository root:

| Experiment | Command | Reference |
| --- | --- | --- |
| Synthetic tensors without noise | `python run_fastrank_synthetic_no_noise.py` | Section 5.1.1 |
| Synthetic tensors with noise | `python run_fastrank_synthetic_noise.py` | Section 5.1.2 |
| Known-rank tensors | `python run_fastrank_known_rank.py` | Section 5.2 |
| CoDeX-S rank estimation | `python run_fastrank_codex_s.py` | Section 5.3 |
| Higher-order tensor demo | `python run_fastrank_higher_order.py` | Supplementary Section B |

FRAPPE is excluded from the synthetic scripts' `models_to_run` lists by default to keep runtimes short. Add `"frappe"` to those lists to run the included baseline.

Expected FastRank results on the provided data:

| Dataset | Rank estimate / error |
| --- | --- |
| Noiseless synthetic tensors | MAE: 0.0000 |
| Noisy synthetic tensors | MAE: 7.0800 |
| amino / dorrit / sugar / tongue | 3 / 5 / 3 / 4 |
| CoDeX-S | 368 |

Runtimes depend on hardware and numerical libraries. The CoDeX-S script downloads training triples from [CoDeX](https://github.com/tsafavi/codex) and estimates rank; it does **not** train or evaluate the downstream knowledge graph completion model.

## Repository guide

- [`fastrank.py`](fastrank.py): core FastRank estimator; only PyTorch is needed to import it.
- [`frappe.py`](frappe.py): included FRAPPE reimplementation.
- [`utils.py`](utils.py): tensor generation, data loading, and knowledge graph helpers.
- `run_fastrank_*.py`: experiment scripts and the higher-order demo.
- [`requirements.txt`](requirements.txt): pinned dependencies for the experimental scripts.

### Citation

If you use FastRank in your work, please cite:

```bibtex
@InProceedings{pmlr-v300-bougiatiotis26a,
  title     = {FastRank: Fast Tensor Rank Approximation based on Spectral Energy},
  author    = {Bougiatiotis, Konstantinos and Paliouras, Georgios},
  booktitle = {Proceedings of The 29th International Conference on Artificial Intelligence and Statistics},
  pages     = {1873--1881},
  year      = {2026},
  volume    = {300},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v300/bougiatiotis26a.html}
}
```
