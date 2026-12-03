"""Ablate shared GPT-2 number-token encoding and sparse value/digit indicators on F42."""

import argparse
import hashlib
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from cpu_features import CONTEXT_KEYS, context_features, spline_features
from glm_v2 import boost, standardized_margins, token_views
from train import FLOATS, build_views, main, make_training_views

ROOT = Path(__file__).resolve().parent
TOKENIZER_SHA256 = "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
PRECISE = ("amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd")
SCORES = ("velocity_score", "merchant_risk_score")
CATEGORIES = ("merchant_category", "card_type", "auth_method", "channel", "device_type")
GLM_C = 0.02


def shared_codes(fields):
    codes, _ = pd.factorize(np.concatenate(fields), sort=True)
    if (codes < 0).any():
        raise ValueError("Missing number component")
    return codes.reshape(len(fields), -1).astype(np.int32)


def build_joint_views(data, n_train, data_dir, tokenizer_path):
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Unexpected GPT-2 tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    raw, values, coarse = build_views(data, n_train)
    strings = pd.concat(
        [pd.read_csv(data_dir / name, usecols=["id", *FLOATS], dtype={col: str for col in FLOATS})
         for name in ("train.csv", "test.csv")],
        ignore_index=True,
    )
    if len(strings) != len(raw) or not strings.id.is_unique:
        raise ValueError("Unexpected tokenizer row IDs")
    sparse_keys = np.column_stack([values[col] for col in (*CATEGORIES, *FLOATS)] + [
        values[f"{key}_{col}"] for col in FLOATS for key in ("integer", "tenths", "decimals", "prefix")
    ])
    decimals, leading_decimal, integer_token, markov = {}, {}, {}, []
    for col in FLOATS:
        for position, codes in token_views(strings[col], tokenizer).items():
            values[f"bpe:{position}:{col}"] = codes
        parts = strings[col].str.partition(".")
        decimals[col] = parts[2].to_numpy(dtype=str)
        leading_decimal[col] = parts[2].str[:1].to_numpy(dtype=str)
        integer_codes, integers = pd.factorize(parts[0], sort=True)
        if (integer_codes < 0).any():
            raise ValueError(f"Missing integer component in {col}")
        tokens = tokenizer.encode_batch([" " + number for number in integers], add_special_tokens=False)
        integer_token[col] = np.asarray([item.ids[-1] for item in tokens], dtype=np.int32)[integer_codes]
        if col in PRECISE:
            fraction = shared_codes([decimals[col]])[0]
            key = integer_token[col] * (int(fraction.max()) + 1) + fraction
            markov.append(shared_codes([key])[0])
    groups = [shared_codes([fields[col] for col in columns]) for columns, fields in (
        (PRECISE, decimals), (PRECISE, leading_decimal), (SCORES, decimals), (SCORES, integer_token),
    )]
    print(f"Feature views ready: {len(values)} TE keys, {sparse_keys.shape[1]} one-hot keys", flush=True)
    return raw, values, (coarse, sparse_keys, groups, markov)


def encode_shared(groups, markov, y, fit, query):
    target = y[fit]
    prior = target.mean()
    columns = []
    for group in groups:
        size = int(group.max()) + 1
        members = group[:, fit]
        counts = np.stack([np.bincount(c, minlength=size) for c in members])
        positive = np.stack([np.bincount(c, weights=target, minlength=size) for c in members])
        pooled = (positive.sum(axis=0) + 50 * prior) / (counts.sum(axis=0) + 50)
        rates = (positive + 2000 * pooled) / (counts + 2000)
        columns.extend(rates[np.arange(len(group))[:, None], group[:, query]])
    # The first group stores each field's smoothed fraction-token rate.
    for codes, field_rate in zip(markov, columns[:len(PRECISE)]):
        size = int(codes.max()) + 1
        count = np.bincount(codes[fit], minlength=size)[codes[query]]
        positive = np.bincount(codes[fit], weights=target, minlength=size)[codes[query]]
        columns.append((positive + 200 * field_rate) / (count + 200))
    return (logit(np.column_stack(columns)) - logit(prior)).astype(np.float32)


def sparse_margins(dense, indicators, y, threads):
    center = dense[0].mean(axis=0, dtype=np.float64)
    scale = np.maximum(dense[0].std(axis=0, dtype=np.float64), 0.03)
    x = np.column_stack((np.ones(len(y)), (dense[0] - center) / scale))
    dense_width = x.shape[1]
    with threadpool_limits(limits=threads, user_api="blas"):
        warm = LogisticRegression(C=GLM_C, solver="newton-cholesky", max_iter=40, tol=1e-6)
        warm.fit(x[:, 1:], y)
        initial = np.r_[warm.intercept_, warm.coef_[0]]
        dense_coef, sparse_coef = solve_joint_glm(x, indicators[0], y, initial)
        margins = [((block - center) / scale) @ dense_coef[1:]
                   + keys @ sparse_coef + dense_coef[0] for block, keys in zip(dense, indicators)]
    return margins


def solve_joint_glm(x, indicators, y, initial):
    """Use curvature scaling without changing the L2 penalty in the original coordinates."""
    if not sparse.isspmatrix_csr(indicators):
        raise TypeError("Expected CSR indicator matrix")
    regularization = 1 / (GLM_C * len(y))
    dense_penalty = np.full(x.shape[1], regularization)
    dense_penalty[0] = 0
    probability = expit(x @ initial)
    curvature = probability * (1 - probability) / len(y)
    hessian = x.T @ (curvature[:, None] * x)
    hessian.flat[::x.shape[1] + 1] += dense_penalty
    factor = cholesky(hessian, lower=True)
    indicator_transpose = indicators.T
    # One-hot entries equal one, so squared entries and entries coincide.
    indicator_scale = 1 / np.sqrt(indicator_transpose @ curvature + regularization)
    start = np.r_[factor.T @ initial, np.zeros(indicators.shape[1])]

    def coefficients(z):
        dense_coef = solve_triangular(factor, z[:x.shape[1]], lower=True, trans="T")
        return dense_coef, z[x.shape[1]:] * indicator_scale

    def loss_gradient(z):
        dense_coef, sparse_coef = coefficients(z)
        logits = x @ dense_coef + indicators @ sparse_coef
        dense_reg = dense_penalty * dense_coef
        sparse_reg = regularization * sparse_coef
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        loss += 0.5 * (dense_coef @ dense_reg + sparse_coef @ sparse_reg)
        residual = (expit(logits) - y) / len(y)
        dense_grad = solve_triangular(factor, x.T @ residual + dense_reg, lower=True)
        sparse_grad = (indicator_transpose @ residual + sparse_reg) * indicator_scale
        return loss, np.r_[dense_grad, sparse_grad]

    result = minimize(loss_gradient, start, method="L-BFGS-B", jac=True,
                      options={"maxiter": 400, "gtol": 3e-7, "ftol": 1e-14})
    gradient = float(np.max(np.abs(result.jac)))
    print(f"sparse_glm_iterations={result.nit} max_scaled_gradient={gradient:.3g} "
          f"loss={result.fun:.9f} termination={result.message}", flush=True)
    if not result.success or not np.isfinite(result.fun) or gradient > 2e-6:
        raise RuntimeError(f"Sparse GLM failed convergence check: {result.message}, gradient={gradient:.3g}")
    return coefficients(result.x)


def fit_joint(raw, values, context, y, fit, valid, test, threads):
    coarse, sparse_keys, groups, markov = context
    rows = (fit, valid, test)
    encode = partial(encode_shared, groups, markov, y)
    encoded = make_training_views(raw, values, coarse, y, *rows, include_raw=False, extra_encoding=encode)
    extra_width = sum(len(group) for group in groups) + len(markov)
    base = tuple(block[:, :-extra_width] for block in encoded)
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float64)
    indicators = (encoder.fit_transform(sparse_keys[fit]),
                  encoder.transform(sparse_keys[valid]), encoder.transform(sparse_keys[test]))
    result = {}
    for name, dense, use_sparse in (("control", base, False), ("shared", encoded, False),
                                    ("sparse", base, True), ("joint", encoded, True)):
        started = monotonic()
        print(f"{name} fit started", flush=True)
        margins = (sparse_margins(dense, indicators, y[fit], threads) if use_sparse
                   else standardized_margins(dense, y[fit], threads))
        result[f"glm_{name}"] = margins[1:]
        features = [np.column_stack((raw[index], matrix)) for index, matrix in zip(rows, dense)]
        result[f"offset_{name}"] = boost(features, margins, y[fit], threads)
        print(f"{name} completed seconds={monotonic() - started:.1f}", flush=True)
    return result


def structured_parts(raw, values, context, y, rows, extra_encoding=None):
    coarse, _, groups, markov = context
    fit, valid, test = rows

    def encode(a, b):
        token = encode_shared(groups, markov, y, a, b)
        ranks = np.column_stack(context_features(values, a, b)).astype(np.float32)
        blocks = (token, ranks) if extra_encoding is None else (token, ranks, extra_encoding(a, b))
        return np.column_stack(blocks)

    encoded = make_training_views(raw, values, coarse, y, *rows, include_raw=False, extra_encoding=encode)
    spline = spline_features(raw, values, fit, np.r_[fit, valid, test])
    smooth = np.split(spline, [len(fit), len(fit) + len(valid)])
    return encoded, smooth


def fit_structured(raw, values, context, y, fit, valid, test, threads):
    rows = (fit, valid, test)
    encoded, smooth = structured_parts(raw, values, context, y, rows)
    control = tuple(x[:, :-len(CONTEXT_KEYS)] for x in encoded)
    variants = {
        "shared": control,
        "shared_context": encoded,
        "shared_splines": [np.column_stack((x, s)) for x, s in zip(control, smooth)],
        "shared_context_splines": [np.column_stack((x, s)) for x, s in zip(encoded, smooth)],
    }
    result = {}
    for name, dense in variants.items():
        started = monotonic()
        margins = standardized_margins(dense, y[fit], threads)
        features = [np.column_stack((raw[index], matrix)) for index, matrix in zip(rows, dense)]
        result[f"glm_{name}"] = margins[1:]
        result[f"offset_{name}"] = boost(features, margins, y[fit], threads)
        print(f"{name} features={dense[0].shape[1]} seconds={monotonic() - started:.1f}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / ".deps/gpt2/tokenizer.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/campaign/cpu_joint_glm")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--structured", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    runner = fit_structured if args.structured else fit_joint
    main(runner, submit_member=None, view_builder=partial(build_joint_views, tokenizer_path=args.tokenizer),
         data_dir=ROOT, out=args.out, threads=args.threads)
