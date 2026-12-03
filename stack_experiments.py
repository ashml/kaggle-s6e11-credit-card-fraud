"""Compare fixed S6E11 recipes on saved OOF/test pairs without fitting models."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from blend import DATA, PUBLIC, TARGET, paired_delta, percentile, sha256

FLAGS = (
    "cvv_retry_count", "prior_disputes", "is_foreign_transaction", "is_new_merchant",
    "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)
SOURCE_LINKS = {
    "wide": "https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298",
    "davut": "https://www.kaggle.com/code/davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal",
    "sameer": "https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found",
    "dhananjay": "https://www.kaggle.com/code/dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953",
    "megayak": "https://www.kaggle.com/datasets/megayak/s6e11-target-first-lm",
    "masaya": "https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof",
}


@dataclass
class Pair:
    oof: np.ndarray
    test: np.ndarray

    def transformed(self, method):
        transform = {"rank": percentile, "logit_rank": lambda x: logit(percentile(x))}[method]
        return Pair(transform(self.oof), transform(self.test))


def arrays_pair(oof, test, n_train, n_test):
    arrays = tuple(np.asarray(values, dtype=np.float64) for values in (oof, test))
    for values, expected in zip(arrays, (n_train, n_test)):
        if values.shape != (expected,) or not np.isfinite(values).all() or np.ptp(values) == 0:
            raise ValueError(f"Invalid member prediction with shape {values.shape}")
    return Pair(*arrays)


def aligned_pair(left, right, columns, reference_oof, reference_test, require_labels=False):
    a, b = [table.set_index("id", verify_integrity=True) for table in (left, right)]
    train_ids, test_ids = reference_oof.id, reference_test.id
    np.testing.assert_array_equal(np.sort(a.index), np.sort(train_ids))
    np.testing.assert_array_equal(np.sort(b.index), np.sort(test_ids))
    a, b = a.loc[train_ids], b.loc[test_ids]
    if require_labels or TARGET in a:
        np.testing.assert_array_equal(a[TARGET], reference_oof[TARGET])
    if require_labels or "fold" in a:
        np.testing.assert_array_equal(a.fold, reference_oof.fold)
    return arrays_pair(a[columns[0]], b[columns[1]], len(a), len(b))


def weighted(pairs, weights):
    return Pair(
        np.average([p.oof for p in pairs], axis=0, weights=weights),
        np.average([p.test for p in pairs], axis=0, weights=weights),
    )


def risk_zones(train, test, y, folds):
    """Refit score thresholds on the training partition of each fold."""
    def risk_view(frame):
        clean = frame[list(FLAGS)].eq(0).all(axis=1).to_numpy()
        return frame.merchant_risk_score.to_numpy(), clean & (frame.velocity_score.to_numpy() <= 4.1)

    train_risk, train_low = risk_view(train)
    test_risk, test_low = risk_view(test)
    counts = []
    masks = [np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)]
    for fold in np.unique(folds):
        fit_positive = (y == 1) & (folds != fold)
        cuts = train_risk[fit_positive].min(), train_risk[fit_positive & train_low].min()
        z1 = (folds == fold) & (train_risk < cuts[0])
        z3 = (folds == fold) & train_low & (train_risk < cuts[1])
        masks[0] |= z1
        masks[1] |= z3
        counts.append({"fold": int(fold), "cut_z1": float(cuts[0]), "cut_z3": float(cuts[1]),
                       "rows_z1": int(z1.sum()), "rows_z3": int(z3.sum()),
                       "fraud_z1": int(y[z1].sum()), "fraud_z3": int(y[z3].sum())})
    query = (test_risk < train_risk[y == 1].min(),
             test_low & (test_risk < train_risk[(y == 1) & train_low].min()))
    return {
        "none": None, "z1": (masks[0], query[0]), "z1_z3": (masks[0] | masks[1], query[0] | query[1]),
    }, counts


def demote(pair, mask):
    if mask is None:
        return pair
    oof, test = (values - flag * (np.ptp(values) + 1)
                 for values, flag in zip((pair.oof, pair.test), mask))
    return Pair(oof, test)


def evaluate(scores, benchmark, y, folds, cvv):
    fold_results = []
    for fold in np.unique(folds):
        valid = folds == fold
        current = roc_auc_score(y[valid], scores[valid])
        base = roc_auc_score(y[valid], benchmark[valid])
        fold_results.append({"fold": int(fold), "auc": float(current), "delta": float(current - base)})
    delta, interval = paired_delta(y, scores, benchmark)
    low_cvv = cvv == 0
    low_rank = benchmark <= np.median(benchmark)
    segments = {}
    for name, rows in (("no_cvv_retries", low_cvv), ("control_bottom_half", low_rank)):
        segments[name] = {
            "rows": int(rows.sum()), "fraud": int(y[rows].sum()),
            "auc": float(roc_auc_score(y[rows], scores[rows])),
            "delta": float(roc_auc_score(y[rows], scores[rows]) - roc_auc_score(y[rows], benchmark[rows])),
        }
    return {
        "auc": float(roc_auc_score(y, scores)), "delta": delta, "paired_95": interval,
        "wins": sum(f["delta"] > 0 for f in fold_results), "folds": fold_results, "segments": segments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", action="append", nargs=3, default=[], metavar=("NAME", "DIR", "COLUMN"))
    parser.add_argument("--only-members", action="store_true", help="Recheck the control and supplied members only")
    parser.add_argument("--out", type=Path, default=DATA / "artifacts/campaign/a01")
    args = parser.parse_args()
    if args.only_members and not args.member:
        parser.error("--only-members needs at least one --member")
    args.out.mkdir(parents=True, exist_ok=True)
    reference_dir = DATA / "artifacts/ensemble"
    reference_oof = pd.read_parquet(reference_dir / "oof.parquet")
    reference_test = pd.read_parquet(reference_dir / "test_scores.parquet")
    y, folds = reference_oof[TARGET].to_numpy(), reference_oof.fold.to_numpy()
    cols = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    train = pd.read_csv(DATA / "train.csv", usecols=[*cols, TARGET])
    test = pd.read_csv(DATA / "test.csv", usecols=cols)
    sample_ids = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"]).id
    np.testing.assert_array_equal(train.id, reference_oof.id)
    np.testing.assert_array_equal(train[TARGET], y)
    np.testing.assert_array_equal(test.id, reference_test.id)
    np.testing.assert_array_equal(test.id, sample_ids)
    zones, zone_checks = risk_zones(train, test, y, folds)
    inputs = {}
    members = {}

    def register(name, pair, paths, quality):
        if not name.isidentifier() or name in members:
            raise ValueError(f"Duplicate or invalid name {name}")
        members[name] = pair
        inputs[name] = {"files": {str(p): sha256(p) for p in paths}, "alignment": quality,
                        "url": SOURCE_LINKS.get(name)}

    def import_arrays(name, a, b):
        pair = arrays_pair(np.load(a, allow_pickle=False), np.load(b, allow_pickle=False), len(train), len(test))
        register(name, pair, (a, b), "Documented official CSV order")

    def import_frames(name, paths, columns, *, parquet=False):
        reader = pd.read_parquet if parquet else pd.read_csv
        pair = aligned_pair(*[reader(p) for p in paths], columns, reference_oof, reference_test, require_labels=parquet)
        register(name, pair, paths, "Official ids and any available target/fold columns checked")

    import_arrays("wide", PUBLIC / "goodpjw/wide_lm_stack_nested.npy", PUBLIC / "goodpjw/wide_lm_stack_test.npy")
    import_frames("davut", (PUBLIC / "wall/oof_wall_stack.csv", PUBLIC / "wall/test_wall_stack.csv"),
                  ("stack_all", "stack_all"))
    if not args.only_members:
        refresh = PUBLIC / "oof_refresh"
        import_frames("sameer", (refresh / "sameer/oof.csv", refresh / "sameer/submission.csv"), ("nested_winner", TARGET))
        import_arrays("dhananjay", refresh / "dhananjay/oof/18_wide_stack_oof.npy",
                      refresh / "dhananjay/oof/18_wide_stack_test.npy")
        import_arrays("megayak", PUBLIC / "lm/lm_oof.npy", PUBLIC / "lm/lm_test.npy")
        import_arrays("masaya", PUBLIC / "masaya/oof.npy", PUBLIC / "masaya/test.npy")
    for name, folder, column in args.member:
        folder = Path(folder)
        import_frames(name, (folder / "oof.parquet", folder / "test_scores.parquet"), (column, column), parquet=True)

    input_array_paths = (reference_dir / "oof.parquet", reference_dir / "test_scores.parquet")
    registered_anchor = Pair(reference_oof.wide_wall_floor.to_numpy(), reference_test.wide_wall_floor.to_numpy())
    recipes = {}
    results = {}
    evaluated = {}

    def add(name, pair, base_recipe, zone, kind):
        pair = demote(pair, zones[zone])
        results[name] = evaluate(pair.oof, registered_anchor.oof, y, folds, train.cvv_retry_count.to_numpy())
        recipes[name] = {**base_recipe, "zone": zone, "kind": kind}
        evaluated[name] = pair
        m = results[name]
        print(f"{name:35s} {m['auc']:.9f} {m['delta']:+.9f} {m['wins']}/5", flush=True)

    anchor_raw = weighted([members[k].transformed("logit_rank") for k in ("wide", "davut")], (.5, .5))
    if args.only_members:
        add("two_logit_rank_z1", anchor_raw,
            {"space": "logit_rank", "weights": {"wide": .5, "davut": .5}}, "z1", "control")
    for method in (() if args.only_members else ("rank", "logit_rank")):
        transformed = {name: members[name].transformed(method) for name in ("wide", "davut", "dhananjay", "sameer")}
        for title, keys in (
            ("two", ["wide", "davut"]),
            ("three", ["wide", "davut", "dhananjay"]),
            ("four", ["wide", "davut", "dhananjay", "sameer"]),
        ):
            fixed = weighted([transformed[k] for k in keys], np.ones(len(keys)))
            for zone in zones:
                add(f"{title}_{method}_{zone}", fixed,
                    {"space": method, "weights": {k: 1 / len(keys) for k in keys}}, zone, "ablation")
    replay = evaluated["two_logit_rank_z1"]
    np.testing.assert_array_equal(np.argsort(replay.oof), np.argsort(registered_anchor.oof))
    np.testing.assert_array_equal(np.argsort(replay.test), np.argsort(registered_anchor.test))
    public_lms = [] if args.only_members else ["megayak", "masaya"]
    for name in [*public_lms, *[member[0] for member in args.member]]:
        member = members[name].transformed("logit_rank")
        for fraction in (0.05, 0.10, 0.20):
            candidate = weighted((anchor_raw, member), (1 - fraction, fraction))
            add(f"anchor_{name}_{round(fraction * 100)}", candidate,
                {"space": "logit_rank", "weights": {"two_logit_rank_none": 1 - fraction, name: fraction}},
                "z1", "primary" if fraction == 0.10 else "sensitivity")
    manifest = {
        "benchmark": "wide_wall_floor",
        "benchmark_auc": float(roc_auc_score(y, registered_anchor.oof)),
        "reference_files": {str(path): sha256(path) for path in input_array_paths},
        "fold_sha256": hashlib.sha256(folds.astype(np.int8).tobytes()).hexdigest(),
        "zone_checks": zone_checks, "members": inputs, "recipes": recipes, "metrics": results,
        "caveat": "Scores share upstream fold training. Paired intervals condition on saved predictions and ignore recipe selection.",
    }
    target = args.out / "metrics.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(target)


if __name__ == "__main__":
    main()
