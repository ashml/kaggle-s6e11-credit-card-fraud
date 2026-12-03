"""Five-fold CPU ablations of numeric neighborhoods and conditional fraud risk."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import SplineTransformer

from glm_v2 import boost, standardized_margins
from train import FLOATS, encoding_columns, main, make_training_views

ROOT = Path(__file__).resolve().parent
LOCAL_MASS = (250, 2000)
PAIR_KEYS = (
    ("merchant_category", "merchant_risk_score"),
    ("merchant_category", "bin_amount_usd"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("txn_count_last_24h", "bin_velocity_score"),
    ("merchant_category", "customer_age"),
    ("bin_amount_usd", "bin_merchant_risk_score"),
    ("bin_hours_since_last_txn", "bin_velocity_score"),
    ("customer_age", "bin_merchant_risk_score"),
)
CONTEXT_KEYS = (
    ("merchant_category", "merchant_risk_score"),
    ("merchant_category", "amount_usd"),
    ("txn_count_last_24h", "velocity_score"),
    ("is_foreign_transaction", "distance_from_home_km"),
    ("channel", "hours_since_last_txn"),
)
SPLINE_KEYS = ("merchant_risk_score", "velocity_score", "amount_usd")


def numeric_histogram(codes, fit, target):
    size = int(codes.max()) + 1
    observed = codes[fit]
    return np.bincount(observed, minlength=size), np.bincount(observed, weights=target, minlength=size)


def local_features(values, fit, query, target):
    prior = target.mean()
    columns = []
    for name in FLOATS:
        codes = values[name]
        total, positives = numeric_histogram(codes, fit, target)
        support = np.r_[0, np.cumsum(total)]
        fraud = np.r_[0., np.cumsum(positives)]
        location = np.arange(len(total))
        for mass in LOCAL_MASS:
            first = np.minimum(location, np.searchsorted(support, support[:-1] - mass, side="left"))
            last = np.searchsorted(support, support[1:] + mass, side="right") - 1
            n = support[last] - support[first] - total
            p = fraud[last] - fraud[first] - positives
            local = (p + 30 * prior) / (n + 30)
            columns.append((logit(local) - logit(prior))[codes[query]])
            if mass == LOCAL_MASS[0]:
                exact = (positives + 40 * local) / (total + 40)
                columns.append((logit(exact) - logit(local))[codes[query]])
    return columns


def pair_features(values, fit, query, target):
    prior = target.mean()
    columns = []
    for left, right in PAIR_KEYS:
        a, b = values[left], values[right]
        width = int(b.max()) + 1
        na, pa = numeric_histogram(a, fit, target)
        nb, pb = numeric_histogram(b, fit, target)
        log_a = logit((pa + 40 * prior) / (na + 40))
        log_b = logit((pb + 40 * prior) / (nb + 40))
        additive = log_a[:, None] + log_b[None, :] - logit(prior)
        key = a[fit] * width + b[fit]
        count = np.bincount(key, minlength=additive.size).reshape(additive.shape)
        positives = np.bincount(key, weights=target, minlength=additive.size).reshape(additive.shape)
        posterior = (positives + 150 * expit(additive)) / (count + 150)
        columns.append((logit(posterior) - additive)[a[query], b[query]])
    return columns


def context_features(values, fit, query):
    columns = []
    for group, field in CONTEXT_KEYS:
        a, b = values[group], values[field]
        height, width = int(a.max()) + 1, int(b.max()) + 1
        count = np.bincount(a[fit] * width + b[fit], minlength=height * width).reshape(height, width)
        joint_midrank = np.cumsum(count, axis=1) - 0.5 * count
        marginal = joint_midrank.sum(axis=0) / len(fit)
        group_rank = (joint_midrank + 500 * marginal) / (count.sum(axis=1, keepdims=True) + 500)
        columns.append(group_rank[a[query], b[query]] - marginal[b[query]])
    return columns


def spline_features(raw, values, fit, query):
    columns = [list(values).index(name) for name in SPLINE_KEYS]
    x_fit, x_query = (raw[np.ix_(rows, columns)] for rows in (fit, query))
    for matrix in (x_fit, x_query):
        matrix[:, 2] = np.log1p(matrix[:, 2])
    splines = SplineTransformer(n_knots=7, degree=2, knots="quantile", include_bias=False)
    smooth = splines.fit(x_fit).transform(x_query)
    center, scale = np.median(x_fit, axis=0), np.maximum(np.std(x_fit, axis=0), 1e-6)
    risk, velocity, amount = np.clip((x_query - center) / scale, -4, 4).T
    merchant = values["merchant_category"][query, None] == np.arange(values["merchant_category"].max() + 1)
    cvv = values["cvv_retry_count"][query] > 0
    return np.column_stack((smooth, merchant * risk[:, None], merchant * amount[:, None],
                            cvv * risk, cvv * velocity)).astype(np.float32)


def train_feature_ablations(raw, values, coarse, y, fit, valid, test, threads):
    def encode(fitted, query):
        target = y[fitted]
        return np.asarray(
            local_features(values, fitted, query, target) + pair_features(values, fitted, query, target)
            + context_features(values, fitted, query), dtype=np.float32,
        ).T

    encoded = make_training_views(raw, values, coarse, y, fit, valid, test,
                                  include_raw=False, extra_encoding=encode)
    strides = np.cumsum((len(encoding_columns(values)), (len(LOCAL_MASS) + 1) * len(FLOATS),
                         len(PAIR_KEYS), len(CONTEXT_KEYS)))
    if encoded[0].shape[1] != strides[-1]:
        raise ValueError("Unexpected feature block sizes")
    blocks_by_partition = [np.split(matrix, strides[:-1], axis=1) for matrix in encoded]
    spline = spline_features(raw, values, fit, np.r_[fit, valid, test])
    smooth = np.split(spline, [len(fit), len(fit) + len(valid)])
    variants = {
        "control": (), "local": (1,), "pairs": (2,), "context": (3,), "splines": (4,),
        "all_features": (1, 2, 3, 4),
    }
    result = {}
    for name, additions in variants.items():
        started = monotonic()
        matrices = []
        for blocks, extra in zip(blocks_by_partition, smooth):
            groups = (*blocks, extra)
            matrices.append(np.column_stack([groups[i] for i in (0, *additions)]))
        margins = standardized_margins(matrices, y[fit], threads)
        result[f"glm_{name}"] = margins[1:]
        if name in {"control", "all_features"}:
            features = [np.column_stack((raw[rows], matrix))
                        for rows, matrix in zip((fit, valid, test), matrices)]
            result[f"offset_{name}"] = boost(features, margins, y[fit], threads)
        print(f"{name} features={matrices[0].shape[1]} seconds={monotonic()-started:.1f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/campaign/cpu_features")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    main(train_feature_ablations, submit_member=None, data_dir=ROOT, out=args.out, threads=args.threads)
