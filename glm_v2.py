"""CPU ablations for converged GLM offsets and GPT-2 number tokens."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from train import FLOATS, SEED, build_views, encoding_columns, make_training_views

TOKENIZER_URL = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"


def token_views(strings, tokenizer):
    """Tokenize each distinct original CSV value once."""
    codes, uniques = pd.factorize(strings, sort=True)
    if (codes < 0).any():
        raise ValueError("Missing numeric strings")
    sequence = [item.ids for item in tokenizer.encode_batch(
        [" " + val for val in uniques], add_special_tokens=False
    )]
    if any(not tokens for tokens in sequence):
        raise ValueError("Empty numeric token sequence")
    fields = {
        "first": [tokens[0] for tokens in sequence],
        "second": [tokens[1] if len(tokens) > 1 else -1 for tokens in sequence],
        "last": [tokens[-1] for tokens in sequence],
        "length": [len(tokens) for tokens in sequence],
    }
    return {
        name: pd.factorize(np.asarray(tokens), sort=True)[0][codes].astype(np.int32)
        for name, tokens in fields.items()
    }


def tokenized_views(data, n_train, data_dir):
    from tokenizers import Tokenizer

    raw, values, coarse = build_views(data, n_train)
    strings = pd.concat(
        [pd.read_csv(data_dir / name, usecols=FLOATS, dtype=str) for name in ("train.csv", "test.csv")],
        ignore_index=True,
    )
    if len(strings) != len(raw):
        raise ValueError("Unexpected numeric-string row order")
    with urlopen(TOKENIZER_URL, timeout=60) as response:
        payload = response.read()
    print(f"tokenizer_sha256={hashlib.sha256(payload).hexdigest()}", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        tokenizer_file = Path(folder) / "tokenizer.json"
        tokenizer_file.write_bytes(payload)
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    for col in FLOATS:
        for name, codes in token_views(strings[col], tokenizer).items():
            values[f"bpe:{name}:{col}"] = codes
    return raw, values, coarse


def standardized_margins(encoded, y, threads):
    """Scale on the fit rows and use a second-order solver."""
    center = encoded[0].mean(axis=0, dtype=np.float64)
    scale = np.maximum(encoded[0].std(axis=0, dtype=np.float64), 0.03)
    xa = np.ascontiguousarray((encoded[0] - center) / scale)
    with threadpool_limits(limits=threads, user_api="blas"):
        glm = LogisticRegression(C=0.02, solver="newton-cholesky", max_iter=40, tol=1e-6)
        glm.fit(xa, y)
        margins = [glm.decision_function((x - center) / scale) for x in encoded]
    print(f"glm_iterations={int(glm.n_iter_[0])} cap=40", flush=True)
    return margins


def boost(features, margins, labels, threads, *, linear_tree=False):
    params = dict(objective="binary", verbosity=-1, num_leaves=4, min_data_in_leaf=100,
                  learning_rate=0.035, feature_fraction=0.85, bagging_freq=1,
                  bagging_fraction=0.82, lambda_l2=4.0, num_threads=threads,
                  force_col_wise=True, seed=SEED, max_bin=127)
    if linear_tree:
        params.update(linear_tree=True, linear_lambda=8.0)
    train = lgb.Dataset(features[0], label=labels, init_score=margins[0], free_raw_data=True)
    model = lgb.train(params, train, num_boost_round=450)
    return [margin + model.predict(x, raw_score=True, num_threads=threads)
            for margin, x in zip(margins[1:], features[1:])]


def train_glm_v2(raw, values, coarse, y, a, b, test_ids, threads, *, normalized_support=False):
    count_keys = set(values)
    names = encoding_columns(values, count_keys)
    material = make_training_views(
        raw, values, coarse, y, a, b, test_ids, count_keys, include_raw=False,
        reference_count_size=500_000 if normalized_support else None,
    )
    if material[0].shape[1] != len(names):
        raise ValueError("Encoding matrix and names disagree")
    v1_counts = {f"count:{col}" for col in FLOATS}
    subsets = {
        "newton": [i for i, name in enumerate(names)
                   if not name.startswith("bpe:") and (not name.startswith("count:") or name in v1_counts)],
        "bpe": [i for i, name in enumerate(names) if not name.startswith("count:") or name in v1_counts],
        "bpe_support": list(range(len(names))),
    }
    if normalized_support:
        subsets = {"bpe_rate": subsets["bpe_support"]}
    result = {}
    for name, columns in subsets.items():
        print(f"view={name} columns={len(columns)}", flush=True)
        encoded = [np.ascontiguousarray(x[:, columns]) for x in material]
        margins = standardized_margins(encoded, y[a], threads)
        features = [np.column_stack((raw[rows], x)) for rows, x in zip((a, b, test_ids), encoded)]
        result[f"glm_{name}"] = margins[1:]
        result[f"offset_{name}"] = boost(features, margins, y[a], threads)
        del features, encoded
    return result
