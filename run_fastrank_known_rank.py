import time
import os
import torch
from fastrank import fastrank_estimate
import numpy as np

# Path to folder with .npy files of the tensors
path_to_data = (
    os.path.join(os.path.dirname(__file__), "fastrank_exp_data", "known_rank_tensors")
)

# Names of the datasets to run for
datasets = ["amino", "dorrit", "sugar", "tongue"]

for name in datasets:
    # Load the data
    tensor = torch.tensor(np.load(os.path.join(path_to_data, f"{name}.npy")))
    # Fill out any missing values with mean value of the tensor (This is needed for dorrit which has missing values).
    tensor[torch.isnan(tensor)] = torch.nanmean(tensor)

    # FastRank Estimate
    time_s = time.time()
    rank = fastrank_estimate(tensor, t=0.95)
    time_end = time.time() - time_s
    print(f"{name} ({list(tensor.shape)}) : FastRank = {rank} (Time: {time_end:.4f})")
