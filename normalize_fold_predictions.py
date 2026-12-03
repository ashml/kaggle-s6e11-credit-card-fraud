"""Diagnose and correct cross-fold score scales using label-free normalization."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from blend import DATA, TARGET, percentile, sha256


def query_cdf(values, sorted_reference):
    left = np.searchsorted(sorted_reference, values, side="left")
    right = np.searchsorted(sorted_reference, values, side="right")
    return (0.5 * (left + right) + 0.5) / (len(sorted_reference) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--column", action="append", default=[])
    parser.add_argument("--parts", action="store_true", help="Read target-first OOF/test archives in parts/fold_*.npz")
    args = parser.parse_args()
    train_path = args.run / "oof.parquet"
    test_path = args.run / "test_scores.parquet"
    raw = pd.read_parquet(train_path)
    query = pd.read_parquet(test_path)
    data = pd.read_parquet(DATA / "artifacts/ensemble/oof.parquet", columns=["id", TARGET, "fold"])
    sample = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"])
    for name in ("id", TARGET, "fold"):
        np.testing.assert_array_equal(raw[name], data[name])
    np.testing.assert_array_equal(query.id, sample.id)
    folds = np.sort(raw.fold.unique())
    np.testing.assert_array_equal(folds, np.arange(5))
    args.out.mkdir(parents=True, exist_ok=True)
    requested = args.column or [c for c in raw if c not in {"id", TARGET, "fold"}]
    oof = raw[["id", TARGET, "fold"]].copy()
    test_scores = query[["id"]].copy()
    truth = oof[TARGET].to_numpy()
    by_fold = [np.flatnonzero(raw.fold.to_numpy() == fold) for fold in folds]
    pattern = "parts/fold_{}.npz" if args.parts else "test_fold_{}.npz"
    fold_files = [args.run / pattern.format(fold) for fold in folds]
    scores = []
    for rows, file in zip(by_fold, fold_files):
        with np.load(file, allow_pickle=False) as archive:
            if args.parts:
                np.testing.assert_array_equal(archive["validation_id"], raw.id.iloc[rows])
                np.testing.assert_array_equal(archive["test_id"], query.id)
                for model in requested:
                    np.testing.assert_array_equal(archive[f"oof_{model}"], raw[model].iloc[rows])
                scores.append({model: archive[f"test_{model}"] for model in requested})
            else:
                np.testing.assert_array_equal(archive["id"], query.id)
                scores.append({model: archive[model] for model in requested})
    metrics = {}
    for name in requested:
        raw_score = raw[name].to_numpy()
        raw_query = [fold[name] for fold in scores]
        if (not np.isfinite(raw_score).all() or
                any(s.shape != (len(query),) or not np.isfinite(s).all() for s in raw_query)):
            raise ValueError(f"Invalid fold scores for {name}")
        np.testing.assert_allclose(np.mean(raw_query, axis=0), query[name], rtol=1e-6, atol=1e-7)
        percentile_oof = np.full(len(raw), np.nan)
        query_cdf_oof = np.full(len(raw), np.nan)
        for rows, fold_query in zip(by_fold, raw_query):
            percentile_oof[rows] = percentile(raw_score[rows])
            query_cdf_oof[rows] = query_cdf(raw_score[rows], np.sort(fold_query))
        for mode, validation in (("foldrank", percentile_oof), ("testcdf", query_cdf_oof)):
            column = f"{name}_{mode}"
            oof[column] = validation
            test_scores[column] = np.mean([percentile(s) for s in raw_query], axis=0)
        metrics[name] = {
            "raw_auc": roc_auc_score(truth, raw_score),
            "fold_rank_auc": roc_auc_score(truth, percentile_oof),
            "test_cdf_auc": roc_auc_score(truth, query_cdf_oof),
            "raw_fold_auc": [roc_auc_score(truth[rows], raw_score[rows]) for rows in by_fold],
            "raw_fold_median": [float(np.median(raw_score[rows])) for rows in by_fold],
            "test_fold_median": [float(np.median(s)) for s in raw_query],
        }
        report = metrics[name]
        print(f"{name}: raw {report['raw_auc']:.9f} | fold ranks {report['fold_rank_auc']:.9f} "
              f"| test CDF {report['test_cdf_auc']:.9f}", flush=True)
    oof.to_parquet(args.out / "oof.parquet", index=False)
    test_scores.to_parquet(args.out / "test_scores.parquet", index=False)
    summary = {
        "metrics": metrics,
        "sources": {str(path): sha256(path) for path in (train_path, test_path, *fold_files)},
        "validation": "No label is used to fit score maps. Shared fold OOF selection remains exploratory.",
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
