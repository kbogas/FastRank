import h5py
import pandas as pd
from fastrank import fastrank_estimate
from frappe import self_supervised_mirror
import numpy as np
from tqdm import trange
import torch
import time

results = []

models_to_run = ["fastrank"]
t = 0.9999


with h5py.File(
    f"./fastrank_exp_data/synthetic_data/noise_300.h5", "r", libver="latest"
) as f:
    ranks_orig = np.array(f["ranks"])
    n_ten = np.array(f["n_tens"])
    for i in trange(0, n_ten):
        ten = torch.tensor(np.array(f[str(i)]))
        cor_rank = ranks_orig[i]

        cur_res = {"id": i, "shape": list(ten.shape), "correct_rank": cor_rank}

        for model_name in models_to_run:  # , 'concordia', 'autoten']:
            st_time = time.perf_counter()
            if model_name == "fastrank":
                pred_rank = fastrank_estimate(
                    ten,
                    t=t,
                )
            elif model_name == "frappe":
                (feats, ranks), pred_rank = self_supervised_mirror(
                    ten,
                    max_rank=50,
                    loading_bar=True,
                )

            end_time = time.perf_counter()
            time_needed = end_time - st_time
            cur_res[f"{model_name}_rank"] = pred_rank
            cur_res[f"{model_name}_time"] = time_needed

        results.append(cur_res)


# Print results
results = pd.DataFrame(results)
for model_name in models_to_run:
    print(f"{model_name}\n")
    diff = np.abs(results["correct_rank"] - results[f"{model_name}_rank"])
    print(f"MAE: {diff.mean():.4f} ± {diff.std():.4f}")

    print(
        f"Time: {results[f'{model_name}_time'].mean():.4f} ± {results[f'{model_name}_time'].std():.4f}"
    )
    print(f"\n")
