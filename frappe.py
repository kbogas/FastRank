# THE FOLLOWING IS TAKEN AS IS IN https://github.com/willshiao/frappe

import numpy as np
import torch
import random
import tensorly as tl
from utils import generate_one_tensor
from lightgbm.sklearn import LGBMRegressor
from tqdm import trange

tl.set_backend("pytorch")


def subsample_factors(cp_ten, n_factors=10):
    weights, facts = cp_ten
    out = []
    n_cols = facts[0].size(1)
    w = torch.ones(n_cols)

    for fact in facts:
        idxs = torch.multinomial(w, n_factors)
        out.append(fact[:, idxs])
    return (w[:n_factors], out)


def self_supervised_mirror(
    ten,
    n_estimators=1000,
    max_rank=20,
    synth_per_rank=10,
    loading_bar=False,
    syn_min_noise=0,
    syn_max_noise=0.1,
    random_state=42,
):
    model = LGBMRegressor(n_estimators=n_estimators, random_state=random_state)
    out = []
    ranks = []
    ndim = len(ten.size())
    n_el = torch.numel(ten)
    is_zero = (ten == 0).sum()
    base_sparsity = is_zero / n_el

    synth_range = (
        trange(2, max_rank, desc="Generating synthetic samples")
        if loading_bar
        else range(2, max_rank)
    )
    for r in synth_range:
        for n in range(synth_per_rank):
            # selection = (r * synth_per_rank + n) % 3
            sparsity = float(base_sparsity)
            noise = random.uniform(syn_min_noise, syn_max_noise)
            sparse_noise = True

            new_ten = generate_one_tensor(
                dims=list(ten.shape),
                rank=r,
                sparsity=sparsity,
                sparse_noise=sparse_noise,
                noise=noise,
            )
            # new_ten[sparsity_mask] = 0
            new_feats = extract_features(new_ten)
            out.append(new_feats)
            ranks.append(r)

    feats = torch.vstack(out).numpy()
    # print("feats", feats, feats.shape)
    # print("ranks", ranks)
    ranks = np.array(ranks)
    model.fit(feats, ranks)

    ten_feats = extract_features(ten).view(1, -1).numpy()
    ten_pred = model.predict(ten_feats).ravel()[0]

    ret = (feats, ranks), ten_pred
    return ret


FEATURE_NAMES = [
    "dimension_I",
    "dimension_J",
    "dimension_K",
    "number_of_non-zeros",
    "min_number_of_non-zeros_over_all_(1-2)-mode_slices",
    "median_number_of_non-zeros_over_all_(1-2)-mode_slices",
    "max_number_of_non-zeros_over_all_(1-2)-mode_slices",
    "min_number_of_non-zeros_over_all_(1-3)-mode_slices",
    "median_number_of_non-zeros_over_all_(1-3)-mode_slices",
    "max_number_of_non-zeros_over_all_(1-3)-mode_slices",
    "min_number_of_non-zeros_over_all_(2-3)-mode_slices",
    "median_number_of_non-zeros_over_all_(2-3)-mode_slices",
    "max_number_of_non-zeros_over_all_(2-3)-mode_slices",
    *[
        f"min_rank_over_all_(1-2)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"min_nnz_over_(1-2)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"median_nnz_over_(1-2)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"max_nnz_over_(1-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"min_nnz_over_(1-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"median_nnz_over_(1-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"max_nnz_over_(2-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"min_nnz_over_(2-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    *[
        f"median_nnz_over_(2-3)-mode_slices_with_thresh={x}"
        for x in np.round(np.arange(0.1, 1.0, 0.1), 1)
    ],
    "max_corr_over_(1-2)-mode_slices",
    "min_corr_over_(1-2)-mode_slices",
    "median_corr_over_(1-2)-mode_slices",
    "max_corr_over_(1-3)-mode_slices",
    "min_corr_over_(1-3)-mode_slices",
    "median_corr_over_(1-3)-mode_slices",
    "max_corr_over_(2-3)-mode_slices",
    "min_corr_over_(2-3)-mode_slices",
    "median_corr_over_(2-3)-mode_slices",
]


def three_samp(vec):
    filt_vec = vec[torch.isfinite(vec)]
    if filt_vec.numel() == 0:
        return 0, 0, 0
    return torch.min(filt_vec), torch.median(filt_vec), torch.max(filt_vec)


def three_samp_alt(vec):
    filt_vec = vec[torch.isfinite(vec)]
    if filt_vec.numel() == 0:
        return 0, 0, 0
    return torch.max(filt_vec), torch.min(filt_vec), torch.median(filt_vec)


def corr_pairs(X, axis):
    n = X.size(axis)
    corrs = []
    centered_slices = [
        X.select(axis, i) - torch.mean(X.select(axis, i)) for i in range(n)
    ]
    summed = [torch.sum(torch.square(centered_slices[i])) for i in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            num = torch.dot(centered_slices[i].view(-1), centered_slices[j].view(-1))
            denom = torch.sqrt(summed[i] * summed[j])
            corrs.append(num / denom)
    return torch.tensor(corrs)


# norm_type can either be min-max (default) or z
def extract_features(ten, norm_type="min-max", calculate_rank=True):
    feat = torch.empty(112)
    feat[:] = float("nan")

    # dimensions i, j, k
    feat[0], feat[1], feat[2] = ten.shape

    # nnz
    feat[3] = (ten >= 0.00001).sum()

    # get nnz per slice along (1,2)-mode slices
    feat[4], feat[5], feat[6] = three_samp(torch.count_nonzero(ten, (0, 1)))
    # get nnz per slice along (1,3)-mode slices
    feat[7], feat[8], feat[9] = three_samp(torch.count_nonzero(ten, (0, 2)))
    # get nnz per slice along (2,3)-mode slices
    feat[10], feat[11], feat[12] = three_samp(torch.count_nonzero(ten, (1, 2)))

    if calculate_rank:
        # get rank along (1,2)-mode slices
        m12_ranks = torch.linalg.matrix_rank(torch.transpose(ten, 0, 2))
        feat[13], feat[14], feat[15] = three_samp(m12_ranks)

        # get rank along (1,3)-mode slices
        m13_ranks = torch.linalg.matrix_rank(torch.transpose(ten, 0, 1))
        feat[16], feat[17], feat[18] = three_samp(m13_ranks)

        # get rank along (2,3)-mode slices
        m23_ranks = torch.linalg.matrix_rank(ten)
        feat[19], feat[20], feat[21] = three_samp(m23_ranks)
    else:
        feat[13:22] = 0

    # normalize tensor
    norm_ten = torch.clone(ten).detach()
    if norm_type == "min-max":
        min_ten = torch.min(ten)
        max_ten = torch.max(ten)
        norm_ten = (norm_ten - min_ten) / (max_ten - min_ten)
    elif norm_type == "z":
        ten_mean = torch.mean(ten)
        ten_std, ten_mean = torch.std_mean(ten, ten.size())
        norm_ten = (norm_ten - ten_mean) / ten_std
    else:
        raise NotImplementedError("Unknown norm_type: " + norm_type)

    # make thresholds
    threshs = torch.linspace(0.1, 0.9, 9)
    thresh_tens = [(norm_ten < thresh) for thresh in threshs]

    max12 = []
    min12 = []
    med12 = []
    max13 = []
    min13 = []
    med13 = []
    max23 = []
    min23 = []
    med23 = []

    for thresh_ten in thresh_tens:
        n = ten.size(2)
        thresh_12 = torch.zeros(n)
        for k in range(n):
            thresh_12[k] = thresh_ten[:, :, k].sum()
        tmin, tmed, tmax = three_samp(thresh_12)
        min12.append(tmin)
        med12.append(tmed)
        max12.append(tmax)

        n = ten.size(1)
        thresh_13 = torch.zeros(n)
        for k in range(n):
            thresh_13[k] = thresh_ten[:, k, :].sum()
        tmin, tmed, tmax = three_samp(thresh_13)
        min13.append(tmin)
        med13.append(tmed)
        max13.append(tmax)

        n = ten.size(0)
        thresh_23 = torch.zeros(n)
        for k in range(n):
            thresh_23[k] = thresh_ten[k, :, :].sum()
        tmin, tmed, tmax = three_samp(thresh_23)
        min23.append(tmin)
        med23.append(tmed)
        max23.append(tmax)

    # Assign ranges
    to_append = [max12, min12, med12, max13, min13, med13, max23, min23, med23]

    idx = 22
    trange = len(thresh_tens)
    for x in to_append:
        feat[idx : idx + trange] = torch.tensor(x)
        idx += trange

    assert idx == 103

    corr_12 = corr_pairs(norm_ten, 2)
    corr_13 = corr_pairs(norm_ten, 1)
    corr_23 = corr_pairs(norm_ten, 0)
    feat[103], feat[104], feat[105] = three_samp_alt(corr_12)
    feat[106], feat[107], feat[108] = three_samp_alt(corr_13)
    feat[109], feat[110], feat[111] = three_samp_alt(corr_23)

    # exclude rank features if we have them disabled
    if not calculate_rank:
        feat = torch.concat([feat[:13], feat[22:]])

    if torch.isnan(feat).sum() != 0:
        print("Dumping features:")
        for i in range(len(feat)):
            print(f"{FEATURE_NAMES[i]}: {feat[i]}")
        raise RuntimeError("NaN feature found")

    return feat


if __name__ == "__main__":
    from utils import generate_diverse_tensors, set_all_seeds
    import time
    import numpy as np

    set_all_seeds(42)
    num_samples = 5
    add_noise = False
    max_rank = 50

    all_tens, all_ranks, all_factors, noise_levels = generate_diverse_tensors(
        num_samples, add_noise=False, max_rank=max_rank
    )
    print(f"Generated {num_samples} tensors:")
    print(f"Shapes: {[sorted(list(t.shape)) for t in all_tens]}\t Ranks: {all_ranks}")

    preds = []

    time_s = time.time()
    for t in all_tens:
        (feats, ranks), rank = self_supervised_mirror(
            t,
            max_rank=2 * max_rank,
            loading_bar=True,
        )
        preds.append(rank)
    time_end = time.time() - time_s
    diffs = np.abs(np.array(all_ranks) - np.array(preds))
    print(
        f"FastRank: {np.mean(diffs):.2f} ± {np.std(diffs)} \t Time: {time_end/num_samples:.4f}"
    )
