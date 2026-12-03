"""Kaggle CPU comparison of fixed family blending and cross-fitted L2 stacking."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from blend import TARGET, percentile, sha256
from stack_experiments import FLAGS, aligned_pair, arrays_pair, demote, evaluate, risk_zones, weighted

DATASETS = {
    "wide": "s6e11-fraud-series-artifacts",
    "davut": "s6e11-the-0-9526-wall-who-still-adds-signal",
    "sameer": "s6e11-fraud-wide-pooled-stack-every-bank-found",
    "dhananjay": "s6e11-fraud-part-3-final-blend-lb-0-953",
    "megayak": "s6e11-target-first-lm",
    "masaya": "s6e11-gpt2-target-first-oof",
    "own": "s6e11-digit-glm-offset-oof",
}


def cross_fitted_logits(features, query, y, folds, penalty):
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Train the meta-model in the Kaggle notebook")
    validation = np.full(len(y), np.nan)
    test_folds = []
    weights = []
    with threadpool_limits(limits=4, user_api="blas"):
        for fold in np.unique(folds):
            fit = folds != fold
            model = LogisticRegression(C=penalty, solver="newton-cholesky", max_iter=40, tol=1e-8)
            model.fit(features[fit], y[fit])
            validation[~fit] = model.decision_function(features[~fit])
            test_folds.append(model.decision_function(query))
            weights.append({"fold": int(fold), "coef": model.coef_[0].tolist(),
                            "intercept": float(model.intercept_[0]), "iterations": int(model.n_iter_[0])})
    return arrays_pair(validation, np.mean(test_folds, axis=0), len(validation), len(query)), weights


def main(extra_members=()):
    started = time.monotonic()
    root = Path("/kaggle/input")
    out = Path("/kaggle/working")
    if not root.is_dir() or not out.is_dir():
        raise RuntimeError("Run this module in Kaggle")
    data, = {p.parent for p in root.rglob("sample_submission.csv") if "playground-series-s6e11" in str(p)}
    columns = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    train = pd.read_csv(data / "train.csv", usecols=[*columns, TARGET])
    test = pd.read_csv(data / "test.csv", usecols=columns)
    y = train[TARGET].to_numpy(np.int8)
    folds = np.full(len(y), -1, dtype=np.int8)
    for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[valid] = fold
    train["fold"] = folds
    np.testing.assert_array_equal(test.id, pd.read_csv(data / "sample_submission.csv", usecols=["id"]).id)
    zones, zone_checks = risk_zones(train, test, y, folds)
    sources = {}

    def paths_for(member, filenames, slug=None):
        slug = slug or DATASETS[member]
        paths = []
        for name in filenames:
            match, = [p for p in root.rglob(name) if slug in p.parts]
            paths.append(match)
        sources[member] = {str(p): sha256(p) for p in paths}
        return paths

    def from_arrays(member, filenames):
        paths = paths_for(member, filenames)
        values = [np.load(p, allow_pickle=False) for p in paths]
        return arrays_pair(*values, len(train), len(test)).transformed("logit_rank")

    def from_frames(member, filenames, names, *, parquet=False, slug=None):
        reader = pd.read_parquet if parquet else pd.read_csv
        frames = [reader(p) for p in paths_for(member, filenames, slug)]
        return aligned_pair(*frames, names, train, test, require_labels=parquet).transformed("logit_rank")

    wide = from_arrays("wide", ("wide_lm_stack_nested.npy", "wide_lm_stack_test.npy"))
    davut = from_frames("davut", ("oof_wall_stack.csv", "test_wall_stack.csv"), ("stack_all", "stack_all"))
    anchor = weighted((wide, davut), (.5, .5))
    sameer = from_frames("sameer", ("oof.csv", "submission.csv"), ("nested_winner", TARGET))
    dhananjay = from_arrays("dhananjay", ("18_wide_stack_oof.npy", "18_wide_stack_test.npy"))
    megayak = from_arrays("megayak", ("lm_oof.npy", "lm_test.npy"))
    masaya = from_arrays("masaya", ("oof.npy", "test.npy"))
    families = {
        "anchor": anchor, "other_stacks": weighted((sameer, dhananjay), (.5, .5)),
        "language_model": weighted((megayak, masaya), (.5, .5)),
        "own_glm_offset": from_frames("own", ("oof.parquet", "test_scores.parquet"),
                                      ("glm_offset", "glm_offset"), parquet=True),
    }
    for name, slug, column in extra_members:
        if name in families:
            raise ValueError(f"Duplicate family {name}")
        families[name] = from_frames(name, ("oof.parquet", "test_scores.parquet"), (column, column),
                                     parquet=True, slug=slug)
    features = np.column_stack([p.oof for p in families.values()])
    query = np.column_stack([p.test for p in families.values()])
    candidates = {"anchor": anchor}
    diagnostics = {}
    for penalty in (0.002, 0.02):
        pair, weights = cross_fitted_logits(features, query, y, folds, penalty)
        name = f"ridge_{penalty:g}".replace(".", "p")
        candidates[name] = pair
        diagnostics[name] = weights
        if penalty == 0.02:
            candidates["anchored_ridge"] = weighted((anchor, pair.transformed("logit_rank")), (.75, .25))

    oof = train[["id", TARGET, "fold"]].copy()
    result = test[["id"]].copy()
    metrics = {}
    baseline = demote(anchor, zones["z1"]).oof
    for name, candidate in candidates.items():
        fixed = demote(candidate, zones["z1"])
        oof[name] = fixed.oof
        result[name] = fixed.test
        metrics[name] = evaluate(fixed.oof, baseline, y, folds, train.cvv_retry_count.to_numpy())
        print(f"{name}: {metrics[name]}", flush=True)
    oof.to_parquet(out / "oof.parquet", index=False)
    result.to_parquet(out / "test_scores.parquet", index=False)
    pd.DataFrame({"id": test.id, TARGET: percentile(result.anchored_ridge.to_numpy())}).to_csv(
        out / "submission_diagnostic.csv", index=False
    )
    summary = {
        "experiment": "M01", "families": list(families), "fold_weights": diagnostics, "metrics": metrics,
        "sources": sources, "zone_checks": zone_checks, "seconds": time.monotonic() - started,
        "fold_sha256": hashlib.sha256(folds.tobytes()).hexdigest(),
        "validation": "Meta-fold holdout on saved base OOF only. Base models are not refitted within the meta-folds.",
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
