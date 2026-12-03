"""Five-fold CPU models for S6E11. Executed in a private Kaggle notebook."""

import hashlib
import json
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

TARGET = "is_fraud"
SEED = 42
FLOATS = (
    "amount_usd", "hours_since_last_txn", "distance_from_home_km",
    "account_balance_usd", "velocity_score", "merchant_risk_score",
)
PAIRS = (
    ("merchant_category", "bin_merchant_risk_score"),
    ("merchant_category", "bin_amount_usd"),
    ("merchant_category", "auth_method"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("auth_method", "cvv_retry_count"),
    ("auth_method", "is_new_merchant"),
    ("is_new_merchant", "bin_merchant_risk_score"),
    ("bin_velocity_score", "txn_count_last_24h"),
    ("bin_merchant_risk_score", "bin_velocity_score"),
    ("cvv_retry_count", "bin_merchant_risk_score"),
    ("auth_method", "bin_merchant_risk_score"),
)


def build_views(data, n_train):
    values = {}
    raw = {}
    for col in data.columns:
        code, _ = pd.factorize(data[col], sort=True)
        values[col] = code.astype(np.int32)
        raw[col] = data[col] if pd.api.types.is_numeric_dtype(data[col]) else code

    coarse = {}
    for col in FLOATS:
        x = data[col].to_numpy()
        cents = np.rint(x * 100).astype(np.int64)
        integer = cents // 100
        length = np.floor(np.log10(np.maximum(integer, 1))).astype(np.int64) + 1
        prefix = integer // (10 ** np.maximum(length - 2, 0))
        bins = np.unique(np.quantile(x[:n_train], np.linspace(0.05, 0.95, 19)))
        coarse[col] = np.searchsorted(bins, x).astype(np.int32)
        digit_views = {
            "decimals": cents % 100, "integer": integer, "tens": integer // 10,
            "tenths": cents // 10, "last_integer": integer % 10,
            "prefix": length * 100 + prefix, "bin": coarse[col],
        }
        for name, view in digit_views.items():
            values[f"{name}_{col}"] = pd.factorize(view, sort=True)[0].astype(np.int32)
        raw[f"decimals_{col}"] = cents % 100
    raw["amount_to_balance"] = data.amount_usd / (1 + data.account_balance_usd.clip(lower=0))
    raw["flag_count"] = data.select_dtypes("bool").sum(axis=1)
    for left, right in PAIRS:
        stride = int(values[right].max()) + 1
        pair = values[left] * stride + values[right]
        values[f"{left}__{right}"] = pd.factorize(pair, sort=True)[0].astype(np.int32)
    raw = pd.DataFrame(raw, dtype=np.float32).to_numpy()
    return raw, values, coarse


def encoding_columns(values, count_keys=()):
    columns = []
    for name in values:
        columns.append(name)
        if name in FLOATS:
            columns.extend((f"count:{name}", f"local:{name}"))
        elif name in count_keys:
            columns.append(f"count:{name}")
    return columns


def encodings(values, coarse, labels, fit, query, count_keys=(), *, count_rate_multiplier=1.0):
    y = labels[fit]
    prior = y.mean()
    columns = []
    for name, codes in values.items():
        size = int(codes.max()) + 1
        count = np.bincount(codes[fit], minlength=size)
        positive = np.bincount(codes[fit], weights=y, minlength=size)
        smooth = 60.0 if "__" in name else 25.0
        rate = (positive + smooth * prior) / (count + smooth)
        columns.append(logit(rate[codes[query]]) - logit(prior))
        if name in FLOATS:
            columns.append(np.log1p(count[codes[query]] * count_rate_multiplier))
            parent = coarse[name]
            parent_count = np.bincount(parent[fit], minlength=20)
            parent_pos = np.bincount(parent[fit], weights=y, minlength=20)
            parent_rate = (parent_pos + 100 * prior) / (parent_count + 100)
            # Estimate the expected positive count at this resolution under a smooth local rate.
            expected = np.bincount(codes[fit], weights=parent_rate[parent[fit]], minlength=size)
            residual = np.log((positive + 1.5) / (expected + 1.5))
            columns.append(residual[codes[query]])
        elif name in count_keys:
            columns.append(np.log1p(count[codes[query]] * count_rate_multiplier))
    return np.asarray(columns, dtype=np.float32).T.copy()


def make_training_views(raw, values, coarse, y, a, b, test_ids, count_keys=(), *,
                        include_raw=True, reference_count_size=None, extra_encoding=None):
    splits = StratifiedKFold(5, shuffle=True, random_state=155)

    def encode(fit, query):
        multiplier = 1.0 if reference_count_size is None else reference_count_size / len(fit)
        base = encodings(values, coarse, y, fit, query, count_keys, count_rate_multiplier=multiplier)
        return base if extra_encoding is None else np.column_stack((base, extra_encoding(fit, query)))

    train_encoding = None
    for idx, held in splits.split(a, y[a]):
        block = encode(a[idx], a[held])
        if train_encoding is None:
            train_encoding = np.empty((len(a), block.shape[1]), dtype=np.float32)
        train_encoding[held] = block
    bt = encode(a, np.r_[b, test_ids])
    validation_encoding, test_encoding = np.split(bt, [len(b)])
    encoded = train_encoding, validation_encoding, test_encoding
    if not include_raw:
        return encoded
    feature_sets = tuple(
        np.column_stack((raw[rows], encoded))
        for rows, encoded in zip((a, b, test_ids), encoded)
    )
    return encoded, feature_sets


def train_models(raw, values, coarse, y, a, b, test_ids, threads):
    encoded, features = make_training_views(raw, values, coarse, y, a, b, test_ids)
    with threadpool_limits(limits=threads, user_api="blas"):
        glm = LogisticRegression(C=0.06, solver="lbfgs", max_iter=150, tol=5e-7)
        glm.fit(encoded[0], y[a])
        margins = [glm.decision_function(x) for x in encoded]
    xa, xb, xt = features
    training = lgb.Dataset(xa, label=y[a], free_raw_data=True)
    config = dict(
        objective="binary", verbosity=-1, num_leaves=4, min_data_in_leaf=100,
        learning_rate=0.035, feature_fraction=0.85, bagging_freq=1,
        bagging_fraction=0.82, lambda_l2=4.0, num_threads=threads,
        force_col_wise=True, seed=SEED, max_bin=127,
    )
    # Fixed round counts preserve the outer fold for scoring.
    shallow = lgb.train(config, training, num_boost_round=1100)
    shallow_pred = [shallow.predict(x, raw_score=True, num_threads=threads) for x in (xb, xt)]
    del shallow
    training.set_init_score(margins[0])
    offset = lgb.train(config, training, num_boost_round=450)
    offset_pred = [
        margin + offset.predict(x, raw_score=True, num_threads=threads)
        for margin, x in zip(margins[1:], (xb, xt))
    ]
    return {
        "digit_glm": margins[1:], "shallow_te": shallow_pred, "glm_offset": offset_pred,
        "fixed_blend": [0.2 * g + 0.2 * s + 0.6 * o for g, s, o in zip(margins[1:], shallow_pred, offset_pred)],
    }


def main(model_runner=train_models, submit_member="fixed_blend", view_builder=None, *,
         data_dir=None, out=Path("/kaggle/working"), threads=4):
    if data_dir is None:
        data_dir, = {
            p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv")
            if "playground-series-s6e11" in str(p)
        }
    out.mkdir(parents=True, exist_ok=True)
    train, test, sample = [
        pd.read_csv(data_dir / name) for name in ("train.csv", "test.csv", "sample_submission.csv")
    ]
    y = train[TARGET].to_numpy(np.int8)
    if not test.id.equals(sample.id) or not train.id.is_unique or not test.id.is_unique:
        raise ValueError("Unexpected competition ID order")
    data = pd.concat([train[test.columns], test], ignore_index=True).drop(columns="id")
    raw, values, coarse = build_views(data, len(y)) if view_builder is None else view_builder(data, len(y), data_dir)
    oof = train[["id", TARGET]].copy()
    oof["fold"] = -1
    test_scores = test[["id"]].copy()
    test_ids = np.arange(len(train), len(data))
    test_by_fold = {}
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    started = monotonic()
    for fold, (a, b) in enumerate(folds.split(y, y)):
        oof.loc[b, "fold"] = fold
        predictions = model_runner(raw, values, coarse, y, a, b, test_ids, threads=threads)
        for name, (validation, test_margin) in predictions.items():
            oof.loc[b, name] = validation
            test_by_fold.setdefault(name, []).append(test_margin)
            print(f"fold={fold} {name}={roc_auc_score(y[b], validation):.7f}", flush=True)
        positives = y[a] == 1
        floor = data.merchant_risk_score.iloc[a[positives]].min()
        veto = data.merchant_risk_score.iloc[b].to_numpy() < floor
        print(f"fold={fold} risk_floor={floor} rows={veto.sum()} positives={y[b][veto].sum()}", flush=True)
        oof.to_parquet(out / f"oof_through_fold_{fold}.parquet", index=False)
        np.savez_compressed(out / f"test_fold_{fold}.npz", id=test.id, **{
            name: score[1] for name, score in predictions.items()
        })
        if fold:
            (out / f"oof_through_fold_{fold - 1}.parquet").unlink()
    metrics = {}
    for name, scores in test_by_fold.items():
        if not np.isfinite(oof[name]).all() or not np.isfinite(scores).all():
            raise ValueError(f"Non-finite predictions for {name}")
        test_scores[name] = np.mean(scores, axis=0)
        fold_scores = [
            roc_auc_score(y[oof.fold == fold], oof.loc[oof.fold == fold, name])
            for fold in range(folds.n_splits)
        ]
        metrics[name] = {"pooled_auc": roc_auc_score(y, oof[name]), "fold_auc": fold_scores}
    oof.to_parquet(out / "oof.parquet", index=False)
    test_scores.to_parquet(out / "test_scores.parquet", index=False)
    if submit_member is not None:
        pd.DataFrame({"id": test.id, TARGET: expit(test_scores[submit_member])}).to_csv(
            out / "submission_own.csv", index=False
        )
    metadata = {
        "metrics": metrics, "split_seed": SEED, "seconds": monotonic() - started,
        "fold_sha256": hashlib.sha256(oof.fold.to_numpy(dtype=np.int8).tobytes()).hexdigest(),
    }
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
