import time
import numpy as np
from utils import generate_diverse_tensors, set_all_seeds
from fastrank import fastrank_estimate
from utils import generate_diverse_tensors


set_all_seeds(1)

# Order of the tensors
order = 4

# Number of synthethic examples to generate
num_samples = 10

# Whether to add noise
add_noise = False

# Default values for t without/with noise
if add_noise:
    t = 0.9999
    noise_str = " With noise! "
else:
    t = 1
    noise_str = " Without noise! "

all_tens, all_ranks, all_factors, noise_levels = generate_diverse_tensors(
    num_samples, add_noise=add_noise, order=order
)

print("\n")

print(f"Generated {num_samples} tensors of shape {len(all_tens[0].shape)} {noise_str}")
# print(f"Shapes: {[sorted(list(t.shape)) for t in all_tens]}\t Ranks: {all_ranks}")

print("\n")

preds = []

time_s = time.time()
for ten in all_tens:
    rank = fastrank_estimate(ten, t=t)
    preds.append(rank)
time_end = time.time() - time_s
diffs = np.abs(np.array(all_ranks) - np.array(preds))
print(
    f"FastRank: {np.mean(diffs):.2f} ± {np.std(diffs)} \t Time: {time_end/num_samples:.4f}"
)
