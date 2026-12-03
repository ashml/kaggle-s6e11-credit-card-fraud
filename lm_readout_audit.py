"""Evaluate target-first order count and likelihood pooling from saved TPU scores."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from blend import DATA, PUBLIC, TARGET, sha256
from stack_experiments import FLAGS, Pair, arrays_pair, demote, evaluate, risk_zones, weighted

VIEWS = {
    "mean_4": (4, False),
    "mean_8": (8, False),
    "mean_16": (16, False),
    "marginal_16": (16, True),
}


def pool_readout(classes, limit, marginal):
    if limit > classes.shape[1] or classes.shape[-1] != 2:
        raise ValueError("Incomplete per-order likelihoods")
    scores = classes[:, :limit, :].astype(np.float64)
    if marginal:
        return np.diff(np.logaddexp.reduce(scores, axis=1), axis=-1)[:, 0]
    return (scores[:, :, 1] - scores[:, :, 0]).mean(axis=1)


def main():
    root = DATA / "artifacts/ensemble"
    train = pd.read_parquet(root / "oof.parquet")
    test = pd.read_parquet(root / "test_scores.parquet")
    y, folds = train[TARGET].to_numpy(), train.fold.to_numpy()
    columns = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    x = pd.read_csv(DATA / "train.csv", usecols=columns)
    q = pd.read_csv(DATA / "test.csv", usecols=columns)
    np.testing.assert_array_equal(x.id, train.id)
    np.testing.assert_array_equal(q.id, test.id)
    zones, checks = risk_zones(x, q, y, folds)
    anchor = Pair(train.wide_wall_equal.to_numpy(), test.wide_wall_equal.to_numpy())
    primary = train.wide_wall_floor.to_numpy()
    path = PUBLIC / "tpu/parts"
    source_hashes = {}
    oof = {name: np.full(len(train), np.nan) for name in VIEWS}
    queries = {name: [] for name in VIEWS}
    for fold in np.unique(folds):
        stem = path / f"gpt2tf_f{fold}"
        files = [stem.with_name(f"{stem.name}_{suffix}.npy") for suffix in ("val_idx", "oof_scores", "test_scores")]
        rows, classes, query_classes = [np.load(file, allow_pickle=False, mmap_mode="r") for file in files]
        source_hashes.update({file.name: sha256(file) for file in files})
        np.testing.assert_array_equal(rows, np.flatnonzero(folds == fold))
        if classes.shape[0] != len(rows) or query_classes.shape[0] != len(test):
            raise ValueError(f"Unexpected score dimensions on fold {fold}")
        for name, options in VIEWS.items():
            oof[name][rows] = pool_readout(classes, *options)
            queries[name].append(pool_readout(query_classes, *options))
    metrics = {}
    for name in VIEWS:
        pair = arrays_pair(oof[name], np.mean(queries[name], axis=0), len(train), len(test))
        probe = weighted((anchor, pair.transformed("logit_rank")), (.9, .1))
        guarded = demote(probe, zones["z1"])
        metrics[name] = {
            "standalone": evaluate(pair.oof, primary, y, folds, x.cvv_retry_count.to_numpy()),
            "anchor_plus_10_percent": evaluate(guarded.oof, primary, y, folds, x.cvv_retry_count.to_numpy()),
        }
        print(name, "solo", f"{metrics[name]['standalone']['auc']:.9f}",
              "blend", f"{metrics[name]['anchor_plus_10_percent']['auc']:.9f}", flush=True)
    out = DATA / "artifacts/campaign/a02"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "https://www.kaggle.com/code/davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep",
        "source_sha256": source_hashes,
        "fold_sha256": hashlib.sha256(folds.astype(np.int8).tobytes()).hexdigest(),
        "views": VIEWS, "zone_checks": checks, "metrics": metrics,
        "status": "diagnostic on the shared F42 predictions",
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
