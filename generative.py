"""Fold-safe empirical-Bayes density ratio and sparse conditional corrections."""

import numpy as np

from train import FLOATS

CONDITIONAL_EDGES = (
    ("merchant_category", "bin_merchant_risk_score"),
    ("merchant_category", "bin_amount_usd"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("auth_method", "cvv_retry_count"),
    ("bin_velocity_score", "txn_count_last_24h"),
)


def counts(codes, fit, y, size):
    observed = codes[fit]
    total = np.bincount(observed, minlength=size).astype(np.float64)
    positive = np.bincount(observed, weights=y, minlength=size)
    return np.stack((total - positive, positive))


def marginal(histogram, strength):
    pooled = histogram.sum(axis=0) + 0.5
    reference = pooled / pooled.sum()
    return (histogram + strength * reference) / (histogram.sum(axis=1, keepdims=True) + strength)


def log_ratio(probability):
    return np.log(probability[1]) - np.log(probability[0])


def numeric_ratio(codes, coarse, fit, query, y):
    """Model the coarse bucket and then the exact value within that bucket."""
    fine_size = int(codes.max()) + 1
    coarse_size = int(coarse.max()) + 1
    fine = counts(codes, fit, y, fine_size)
    bins = counts(coarse, fit, y, coarse_size)
    parent = np.zeros(fine_size, dtype=np.int32)
    parent[codes] = coarse
    q_fine = fine.sum(axis=0) + 0.5
    q_coarse = np.bincount(parent, weights=q_fine, minlength=coarse_size)
    pooled_conditional = q_fine / q_coarse[parent]
    conditional = (fine + 65 * pooled_conditional) / (bins[:, parent] + 65)
    broad = log_ratio(marginal(bins, 32))[coarse[query]]
    fine_residual = log_ratio(conditional)[codes[query]]
    return broad, fine_residual


def interaction_ratio(parent, child, fit, query, y, child_probability):
    width = child_probability.shape[1]
    size = (int(parent.max()) + 1) * width
    joint = parent * width + child
    hist = counts(joint, fit, y, size).reshape(2, -1, width)
    conditional = (hist + 160 * child_probability[:, None, :]) / (hist.sum(axis=2, keepdims=True) + 160)
    return log_ratio(conditional)[parent[query], child[query]] - log_ratio(child_probability)[child[query]]


def train_generative(raw, values, coarse, y, a, b, test_ids, threads):
    query = np.r_[b, test_ids]
    labels = y[a]
    prior = labels.mean()
    base = np.full(len(query), np.log(prior / (1 - prior)))
    numeric_detail = np.zeros(len(query))
    pair_correction = np.zeros(len(query))
    marginal_probability = {}
    for name in values:
        if "__" in name or name.startswith(("bpe:", "decimals_", "integer_", "tens_", "tenths_",
                                           "last_integer_", "prefix_")):
            continue
        codes = values[name]
        if name in FLOATS:
            broad, exact = numeric_ratio(codes, coarse[name], a, query, labels)
            base += broad
            numeric_detail += exact
            continue
        distribution = marginal(counts(codes, a, labels, int(codes.max()) + 1), 32)
        marginal_probability[name] = distribution
        if not name.startswith("bin_"):
            base += log_ratio(distribution)[codes[query]]
    for parent, child in CONDITIONAL_EDGES:
        pair_correction += interaction_ratio(values[parent], values[child], a, query, labels,
                                            marginal_probability[child])
    return {
        name: np.split(score, [len(b)])
        for name, score in {
            "density_coarse": base,
            "density_exact": base + 0.65 * numeric_detail,
            "density_conditional": base + 0.65 * numeric_detail + 0.7 * pair_correction,
        }.items()
    }
