"""Compare shallow CPU XGBoost with and without a frequency block on F42."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from blend import sha256
from train import SEED, TARGET, build_views, encoding_columns, make_training_views

ROOT = Path(__file__).resolve().parent
MEMBERS = ("xgb_digit_te", "xgb_digit_te_freq")
N_FOLDS = 5
ROUNDS = 750
PARAMETERS = {
    "objective": "binary:logistic", "device": "cpu", "tree_method": "hist",
    "max_depth": 2, "max_bin": 127, "eta": 0.06, "min_child_weight": 15,
    "lambda": 4.0, "subsample": 0.85, "seed": SEED,
}


def fit_fold(raw, values, coarse, y, fit, valid, test, threads):
    encoded = make_training_views(
        raw, values, coarse, y, fit, valid, test, count_keys=values,
        include_raw=False, reference_count_size=500_000,
    )
    names = encoding_columns(values, values)
    without_counts = [i for i, name in enumerate(names) if not name.startswith("count:")]
    if encoded[0].shape[1] != len(names):
        raise ValueError("Encoding matrix and feature names disagree")
    features = tuple(np.column_stack((raw[rows], block))
                     for rows, block in zip((fit, valid, test), encoded))
    base_columns = np.r_[np.arange(raw.shape[1]), raw.shape[1] + np.asarray(without_counts)]
    params = {**PARAMETERS, "nthread": threads}
    result = {}
    for name, columns in zip(MEMBERS, (base_columns, slice(None))):
        started = monotonic()
        print(f"{name} training started", flush=True)
        matrix = xgb.QuantileDMatrix(
            features[0][:, columns], label=y[fit], max_bin=params["max_bin"], nthread=threads,
        )
        model = xgb.train(params, matrix, num_boost_round=ROUNDS)
        result[f"{name}_valid"], result[f"{name}_test"] = (
            model.inplace_predict(np.ascontiguousarray(query[:, columns]), predict_type="margin")
            for query in features[1:]
        )
        auc = roc_auc_score(y[valid], result[f"{name}_valid"])
        print(f"{name} auc={auc:.9f} fit_predict_seconds={monotonic() - started:.1f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", choices=range(N_FOLDS),
                        default=list(range(N_FOLDS)), help="Zero-based folds to run. Existing checkpoints are reused.")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/campaign/cpu_xgb_freq")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    train_path, test_path = (ROOT / name for name in ("train.csv", "test.csv"))
    manifest = {
        "parameters": {**PARAMETERS, "nthread": args.threads}, "rounds": ROUNDS,
        "folds": N_FOLDS, "split_seed": SEED, "xgboost_version": xgb.__version__,
        "sha256": {path.name: sha256(path) for path in
                   (train_path, test_path, Path(__file__), ROOT / "train.py")},
    }
    manifest_path = args.out / "run.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Checkpoint settings changed. Choose a new --out directory.")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    train, test = (pd.read_csv(path) for path in (train_path, test_path))
    y = train[TARGET].to_numpy(dtype=np.int8)
    train_id, test_id = train.id.to_numpy(), test.id.to_numpy()
    reference = pd.read_parquet(ROOT / "artifacts/ensemble/oof.parquet", columns=["id", TARGET, "fold"])
    np.testing.assert_array_equal(reference.id, train_id)
    np.testing.assert_array_equal(reference[TARGET], y)
    reference_test = pd.read_parquet(ROOT / "artifacts/ensemble/test_scores.parquet", columns=["id"])
    np.testing.assert_array_equal(reference_test.id, test_id)
    splits = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(y, y))
    checkpoints = [args.out / f"fold_{fold}.npz" for fold in range(N_FOLDS)]
    test_rows = len(train) + np.arange(len(test))
    views = None
    for fold in sorted(set(args.folds)):
        fit, valid = splits[fold]
        np.testing.assert_array_equal(valid, np.flatnonzero(reference.fold == fold))
        if checkpoints[fold].exists():
            print(f"fold={fold} reusing checkpoint", flush=True)
            continue
        if views is None:
            features = pd.concat([train[test.columns], test], ignore_index=True).drop(columns="id")
            views = build_views(features, len(train))
            del features
        started = monotonic()
        print(f"fold={fold} construction started", flush=True)
        predictions = fit_fold(*views, y, fit, valid, test_rows, args.threads)
        elapsed = monotonic() - started
        temp = checkpoints[fold].with_suffix(".tmp")
        with temp.open("wb") as stream:
            np.savez(stream, valid_id=train_id[valid], test_id=test_id, seconds=elapsed, **predictions)
        temp.replace(checkpoints[fold])
        print(f"fold={fold} complete seconds={elapsed:.1f}", flush=True)

    if not all(path.exists() for path in checkpoints):
        return
    oof, query = reference.copy(), reference_test.copy()
    test_margins = {name: [] for name in MEMBERS}
    metrics = {name: {"fold_auc": []} for name in MEMBERS}
    fold_seconds = []
    for (_, valid), path in zip(splits, checkpoints):
        with np.load(path, allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores["valid_id"], train_id[valid])
            np.testing.assert_array_equal(scores["test_id"], test_id)
            fold_seconds.append(float(scores["seconds"]))
            for name in MEMBERS:
                oof.loc[valid, name] = scores[f"{name}_valid"]
                test_margins[name].append(scores[f"{name}_test"])
                metrics[name]["fold_auc"].append(roc_auc_score(y[valid], oof.loc[valid, name]))
    for name in MEMBERS:
        query[name] = np.mean(test_margins[name], axis=0, dtype=np.float64)
        if not np.isfinite(oof[name]).all() or not np.isfinite(query[name]).all():
            raise ValueError(f"Non-finite predictions for {name}")
        metrics[name]["pooled_auc"] = roc_auc_score(y, oof[name])
    oof.to_parquet(args.out / "oof.parquet", index=False)
    query.to_parquet(args.out / "test_scores.parquet", index=False)
    summary = json.dumps({"fold_seconds": fold_seconds, "metrics": metrics}, indent=2, allow_nan=False)
    (args.out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
