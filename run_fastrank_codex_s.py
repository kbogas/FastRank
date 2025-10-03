# Script to re-produce the codex-s rank estimation with FastRank

import time
import pandas as pd
from utils import triples_to_binary_tensor
from fastrank import fastrank_estimate


# Load knowledge graph
df_train: pd.DataFrame = pd.read_csv(
    "https://raw.githubusercontent.com/tsafavi/codex/refs/heads/master/data/triples/codex-s/train.txt",
    sep="\t",
    header=None,
)
df_train.columns = ["head", "rel", "tail"]


# Transform to binary tensor
ten = triples_to_binary_tensor(df_train)
print(f"\nTransformed data to a 3D tensor of shape {list(ten.shape)}...\n")

# FastRank Estimate
time_s = time.time()
rank = fastrank_estimate(ten, t=0.95)
time_end = time.time() - time_s

print(f"Codex-s predicted rank: {rank} (Time: {time_end:.4f} sec.)")
