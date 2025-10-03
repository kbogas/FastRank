import random
import numpy as np
import tensorly as tl
import torch
from tqdm import trange
from torch.linalg import norm
import pandas as pd


def set_all_seeds(seed) -> None:
    # Simple seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    return None


def triples_to_binary_tensor(df: pd.DataFrame) -> torch.Tensor:
    """Helper function to transform a collection of triples to a binary sparse coo torch tensor.

    Args:
        df (pd.DataFrame): The triple collection of the KG, with columns assumed to be ['head', 'rel', 'tail]

    Returns:
        torch.tensor: A {0,1} tensor of shape Entities X Entities X Relations.
    """
    unq_nodes = sorted(
        list(set(df["head"].unique().tolist() + df["tail"].unique().tolist()))
    )
    node2id = {n: i for i, n in enumerate(unq_nodes)}
    unq_rels = df["rel"].unique().tolist()
    rel2id = {r: i for i, r in enumerate(unq_rels)}
    for dict_to_use, col in zip([node2id, rel2id, node2id], ["head", "rel", "tail"]):
        df[f"{col}_indexed"] = df[col].map(dict_to_use)
    s = torch.sparse_coo_tensor(
        df[["head_indexed", "tail_indexed", "rel_indexed"]].values.T,
        [1] * len(df),
        (len(node2id), len(node2id), len(rel2id)),
    )
    return s


def generate_one_tensor(
    dims,
    rank,
    sparsity=None,
    method="rand",
    noise=None,
    sparse_noise=True,
) -> torch.Tensor:
    """
    The create_cp method from FRAPPE: https://github.com/willshiao/frappe/blob/71ba5c01c2e4d2ab4cb57380522e5ea5ae2dd336/python/dset.py#L15
    """
    tl.set_backend("pytorch")

    if method == "rand":
        randfunc = torch.rand
    elif method == "randn":
        randfunc = torch.randn
    else:
        raise NotImplementedError(f"Unknown random method: {method}")

    n_dims = len(dims)
    factors: list[torch.Tensor] = [randfunc((dim, rank)) for dim in dims]

    if sparsity is not None:
        if isinstance(sparsity, float):
            sparsity = [sparsity for _ in range(n_dims)]
        elif not isinstance(sparsity, list) and not isinstance(sparsity, tuple):
            raise ValueError(
                "Sparsity parameter should either be a float or tuple/list."
            )

        # Sparsify factors
        for dim in range(n_dims):
            n_el = dims[dim] * rank
            to_del = round(sparsity[dim] * n_el)
            if to_del == 0:
                continue
            idxs = torch.tensor(random.sample(range(n_el), to_del))
            factors[dim].view(-1)[idxs] = 0

    ten = tl.cp_to_tensor((torch.ones(rank), factors))
    # Add noise
    if noise is not None:
        if sparsity is None or not sparse_noise:
            nten = torch.randn(ten.size())
            ten += noise * (norm(ten) / norm(nten)) * nten
        else:
            flat = ten.view(-1)
            nzs = torch.nonzero(flat, as_tuple=True)[0]
            nvec = torch.randn(nzs.size(0))
            flat[nzs] += noise * (norm(ten) / norm(nvec)) * nvec
    return ten


def generate_diverse_tensors(
    n=100,
    min_dim=2,
    max_dim=100,
    min_rank=2,
    max_rank=100,
    force_rank_lower_than_mid=True,
    loading_bar=True,
    order=3,
    add_noise=True,
    min_noise=0.02,
    max_noise=0.1,
    per_all_dense=0.3,
    per_sparse=0.2,
    min_sparsity=0.01,
    max_sparsity=0.5,
) -> tuple[list[torch.Tensor], np.ndarray, list[torch.Tensor], list[float]]:
    """
    The generate_diverse_tens method from FRAPPE: https://github.com/willshiao/frappe/blob/71ba5c01c2e4d2ab4cb57380522e5ea5ae2dd336/python/dset.py#L129
    """
    all_ranks = []
    all_tens = []
    all_factors = []
    noise_levels = []

    n_dense = round(per_all_dense * n)
    n_sparse = round(per_sparse * n)
    n_mixed = n - (n_dense + n_sparse)
    assert n_mixed >= 0

    sparse_range = (
        trange(n_sparse, desc="Fully Sparse Samples:")
        if loading_bar
        else range(n_sparse)
    )
    for _ in sparse_range:
        dims = [random.randint(min_dim, max_dim) for _ in range(order)]
        sorted_dims = sorted(dims)
        rank = random.randint(min_rank, max_rank)
        if force_rank_lower_than_mid and rank > sorted_dims[1]:
            rank = random.randint(sorted_dims[0], sorted_dims[1])
        if add_noise:
            noise = random.uniform(min_noise, max_noise)
        else:
            noise = None

        sparsity = random.uniform(min_sparsity, max_sparsity)
        # try:
        ten = generate_one_tensor(
            dims,
            rank,
            sparsity=sparsity,
            noise=noise,
        )
        all_tens.append(ten)
        all_ranks.append(rank)
        noise_levels.append(noise)

    dense_range = (
        trange(n_dense, desc="Dense Samples:") if loading_bar else range(n_dense)
    )
    for _ in dense_range:
        dims = [random.randint(min_dim, max_dim) for _ in range(order)]
        sorted_dims = sorted(dims)
        rank = random.randint(min_rank, max_rank)
        if force_rank_lower_than_mid and rank > sorted_dims[1]:
            rank = random.randint(sorted_dims[0], sorted_dims[1])
        if add_noise:
            noise = random.uniform(min_noise, max_noise)
        else:
            noise = None
        try:
            ten = generate_one_tensor(
                dims,
                rank,
                noise=noise,
            )
            all_tens.append(ten)
            all_ranks.append(rank)
            noise_levels.append(noise)
        except Exception as err:
            print(f"ERROR: {err}")

    mixed_range = (
        trange(n_mixed, desc="Mixed Samples:") if loading_bar else range(n_mixed)
    )
    for _ in mixed_range:
        dims = [random.randint(min_dim, max_dim) for _ in range(order)]
        sorted_dims = sorted(dims)
        rank = random.randint(min_rank, max_rank)
        if force_rank_lower_than_mid and rank > sorted_dims[1]:
            rank = random.randint(sorted_dims[0], sorted_dims[1])
        if add_noise:
            noise = random.uniform(min_noise, max_noise)
        else:
            noise = None
        sparsity = random.uniform(min_sparsity, max_sparsity)
        try:
            ten = generate_one_tensor(
                dims,
                rank,
                sparsity=sparsity,
                noise=noise,
                sparse_noise=False,
            )
            all_tens.append(ten)
            all_ranks.append(rank)
            noise_levels.append(noise)
        except Exception as err:
            print(f"ERROR: {err}")

    return all_tens, np.array(all_ranks), all_factors, noise_levels


if __name__ == "__main__":
    from fastrank import fastrank_estimate
    import time

    set_all_seeds(42)
    num_samples = 5
    add_noise = False
    t = 1

    all_tens, all_ranks, all_factors, noise_levels = generate_diverse_tensors(
        num_samples, add_noise=False
    )
    print(f"Generated {num_samples} tensors:")
    print(f"Shapes: {[sorted(list(t.shape)) for t in all_tens]}\t Ranks: {all_ranks}")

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
