# FastRank: Fast Tensor Rank Approximation Based on Spectral Energy

Accompanying code for AISTATS25 submission, please do not redistribute.


## Details
We provide the core code of FastRank (and the used FRAPPE code), alongside the scripts needed for reproducing the FastRank results of the main paper.
Specifically:

1) **fastrank.py**: contains the core implementation of FastRank.
2) **frappe.py**: contains the re-implementation of FRAPPE.
3) **utils.py**: helper functions for synthetic tensor generation, data loading etc.
4) **run_fastrank_X.py**: standalone scripts to re-produce the results of FastRank on the X scenario.
5) **requirements.txt**: required modules for python (For the core FastRank essentially only torch is required).

Moreover, in fastrank.py, frappe.py, utils.py there is an example in the end of the script showcasing the general functionality of each module.

## Experimental Data

The experimental data used for reproducibility can be downloaded [from this anonymous link](https://figshare.com/s/94467837aa36c16d88e0).
Specifically, in the link you will find a folder containing:

1) The 300 synthetic tensors without noise, as described in the Synthetic Tensors without noise section.

2) The 300 synthetic tensors with noise, as described inin the Synthetic Tensors with noise section.

3) The 4 known-rank datasets, amino, dorrit, sugar and tongue, as described in Section 5.2. These datasets can also be found in this [link](https://ucphchemometrics.com/datasets/). Here they've been gathered for efficiency.


The knowledge-graph data can be read directly online from [CoDeX](https://github.com/tsafavi/codex/tree/master) as seen in [the related script](./run_fastrank_codex_s.py).


## Reproducing the results

### Requirements

0) Python version used: Python 3.9.18

1) First install the needed requirements through:

```cmd
pip install -r requirements.txt
```


2) Then download the data from the link above and place them in this folder and unzip them here (with something like ```unzip 28937726.zip```)

### Running the experiments

Simply run the corresponding python script to re-produce the results of the best FastRank model, as presented in the paper.
By default, we have removed FRAPPE for the list of models to be run for speed.

For the results on synthetic tensors without noise (Section Synthetic Tensors no-noise):

```cmd
python run_fastrank_synthetic_no_noise.py

100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 300/300 [00:00<00:00, 343.05it/s]
fastrank

MAE: 0.0000 ± 0.0000
Time: 0.0004 ± 0.0002


fastrank_middle

MAE: 9.8867 ± 13.1401
Time: 0.0000 ± 0.0000


```

For the results on synthetic tensors with noise (Section Synthethic Tensors noise):

```cmd
python run_fastrank_synthetic_noise.py

100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 300/300 [00:00<00:00, 310.71it/s]
fastrank

MAE: 7.0800 ± 8.2758
Time: 0.0004 ± 0.0002



```

For the results on tensors with known-rank (Section Known-rank Tensors):

```cmd
python run_fastrank_known_rank.py

amino ([5, 201, 61]) : FastRank = 3 (Time: 0.0023)
dorrit ([27, 121, 24]) : FastRank = 5 (Time: 0.0003)
sugar ([268, 571, 7]) : FastRank = 3 (Time: 0.0107)
tongue ([13, 10, 5]) : FastRank = 4 (Time: 0.0001)


```

For the results on the KG completion task (Section Knowledge Graph Completion Task):

```cmd
python run_fastrank_codex_s.py


Transformed data to a 3D tensor of shape [2034, 2034, 42]...

Codex-s predicted rank: 368 (Time: 0.3090 sec.)

```


```

For experimenting with higher-order (N > 3) tensors:

```cmd
python run_fastrank_higher_order.py


Fully Sparse Samples:: 100%|███████████████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00, 38.36it/s]
Dense Samples:: 100%|█████████████████████████████████████████████████████████████████████████████████| 3/3 [00:00<00:00, 145.15it/s]
Mixed Samples:: 100%|██████████████████████████████████████████████████████████████████████████████████| 5/5 [00:00<00:00, 99.37it/s]


Generated 10 tensors of shape 4  Without noise! 


FastRank: 0.00 ± 0.0     Time: 0.0084

```
