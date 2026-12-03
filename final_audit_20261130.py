"""Check fixed final-day hypotheses on F42 and on a published held-out correction."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from blend import DATA, PUBLIC, TARGET, paired_delta, percentile, sha256
from stack_experiments import FLAGS, Pair, aligned_pair, arrays_pair, demote, evaluate, risk_zones, weighted

OUT = DATA / "artifacts/final_20261130"
SUBMISSIONS = DATA / "artifacts/submissions_20261129"
NUMERIC = ("amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
           "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
           "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes")
CATEGORICAL = ("merchant_category", "card_type", "auth_method", "channel", "device_type")


def packed_predicates(x, q, minimum):
    fit_masks, query_masks = [], []

    def add(left, right):
        fit_masks.append(np.packbits(left))
        query_masks.append(np.packbits(right))

    for name in NUMERIC:
        train, test = x[name].to_numpy(), q[name].to_numpy()
        for quantile in (.02, .05, .10, .20, .50):
            threshold = np.quantile(train, quantile)
            low, test_low = train <= threshold, test <= threshold
            add(low, test_low)
            if quantile in {.02, .10}:
                add(~low, ~test_low)
    for name in CATEGORICAL:
        for key in x[name].value_counts().loc[lambda count: count >= minimum].index:
            add(x[name].eq(key).to_numpy(), q[name].eq(key).to_numpy())
    for name in FLAGS:
        left, right = x[name].to_numpy(dtype=bool), q[name].to_numpy(dtype=bool)
        add(left, right)
        add(~left, ~right)
    return np.asarray(fit_masks), np.asarray(query_masks)


def fit_rare_cells(x, y, q, n_full, n_full_test):
    minimum = round(750 * len(x) / n_full)
    floor = round(100 * len(q) / n_full_test)
    fit, query = packed_predicates(x, q, minimum)
    positive = np.packbits(y)
    pos_fit = fit & positive
    union = np.zeros(query.shape[1], dtype=np.uint8)
    cells = 0
    for i, j in itertools.combinations_with_replacement(range(len(fit)), 2):
        if (pos_fit[i] & pos_fit[j]).any():
            continue
        if np.bitwise_count(fit[i] & fit[j]).sum() < minimum:
            continue
        cell = query[i] & query[j]
        if np.bitwise_count(cell).sum() < floor:
            continue
        union |= cell
        cells += 1
    return np.unpackbits(union, count=len(q)).astype(bool), cells


def rank_distance(left, right):
    lp, rp = percentile(left), percentile(right)
    gap = np.abs(lp - rp)
    return {"spearman": float(np.corrcoef(lp, rp)[0, 1]),
            "mean_absolute_percentile_change": float(gap.mean()),
            "p99_absolute_percentile_change": float(np.quantile(gap, .99))}


def main(diagnostics_dir=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if diagnostics_dir is not None:
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
    root = DATA / "artifacts/ensemble"
    a, b = (pd.read_parquet(root / file) for file in ("oof.parquet", "test_scores.parquet"))
    columns = list(dict.fromkeys(["id", *NUMERIC, *CATEGORICAL, *FLAGS]))
    train, test = (pd.read_csv(DATA / file, usecols=columns) for file in ("train.csv", "test.csv"))
    np.testing.assert_array_equal(a.id, train.id)
    np.testing.assert_array_equal(b.id, test.id)
    y, folds = a[TARGET].to_numpy(), a.fold.to_numpy()
    zones, _ = risk_zones(train, test, y, folds)
    b00_raw = Pair(a.wide_wall_equal.to_numpy(), b.wide_wall_equal.to_numpy())
    b00 = demote(b00_raw, zones["z1"])
    np.testing.assert_array_equal(np.argsort(b00.oof), np.argsort(a.wide_wall_floor))

    def table_pair(left, right, columns, *, parquet=False):
        reader = pd.read_parquet if parquet else pd.read_csv
        return aligned_pair(reader(left), reader(right), columns, a, b, require_labels=parquet)

    public = DATA / "research/public_refresh_20261126"
    davut = table_pair(PUBLIC / "wall/oof_wall_stack.csv", PUBLIC / "wall/test_wall_stack.csv", ("stack_all",) * 2)
    sameer = table_pair(PUBLIC / "oof_refresh/sameer/oof.csv", PUBLIC / "oof_refresh/sameer/submission.csv",
                        ("nested_winner", TARGET))
    dhan = arrays_pair(*(np.load(public / f"dhan/predictions/oof/18_wide_mix_{s}.npy", allow_pickle=False)
                         for s in ("oof", "test")), len(a), len(b))
    p01_raw = weighted([x.transformed("logit_rank") for x in (davut, sameer, dhan)], (.5, .25, .25))
    p01 = demote(p01_raw, zones["z1_z3"])
    np.testing.assert_allclose(roc_auc_score(y, p01.oof), .9527568549849198, atol=1e-12, rtol=0)
    old = pd.read_csv(SUBMISSIONS / "P01_open_stacks.csv")
    np.testing.assert_array_equal(old.id, b.id)
    np.testing.assert_allclose(old[TARGET], percentile(p01.test), atol=1e-15, rtol=0)
    report = {"baseline": {"B00": roc_auc_score(y, b00.oof), "P01": roc_auc_score(y, p01.oof)},
              "fold_sha256": hashlib.sha256(folds.astype(np.int8).tobytes()).hexdigest(),
              "f42": {}, "heldout": {}, "rank_distance_test": {}}
    report["p01_vs_b00_id_blocks"] = [
        {"rows": len(rows), "delta": roc_auc_score(y[rows], p01.oof[rows]) - roc_auc_score(y[rows], b00.oof[rows])}
        for rows in np.array_split(np.argsort(a.id.to_numpy()), 5)
    ]

    def evaluate_f42(name, pair):
        record = evaluate(pair.oof, p01.oof, y, folds, train.cvv_retry_count.to_numpy())
        record["oof_rank_distance"] = rank_distance(pair.oof, p01.oof)
        record["test_rank_distance"] = rank_distance(pair.test, p01.test)
        report["f42"][name] = record
        print(name, f"{record['auc']:.9f} {record['delta']:+.9f} {record['wins']}/5 {record['paired_95']}",
              flush=True)
        if diagnostics_dir is not None or (record["paired_95"][0] > 0 and record["wins"] >= 4):
            path = (diagnostics_dir / f"late_{name}.csv" if diagnostics_dir is not None
                    else OUT / f"{name}.csv")
            pd.DataFrame({"id": b.id, TARGET: percentile(pair.test)}).to_csv(path, index=False)
            record["candidate"] = {"path": str(path.relative_to(DATA)), "sha256": sha256(path)}
        return record

    evaluate_f42("P01_B00_equal", demote(weighted((p01_raw, b00_raw), (.5, .5)), zones["z1_z3"]))
    for name, folder, column, weight in [
        ("P01_attention10", "cpu_transfer_attention/normalized", "attention_testcdf", .1),
        ("P01_attention05", "cpu_transfer_attention/normalized", "attention_testcdf", .05),
        ("P01_j03_05", "cpu_joint_structured/normalized", "offset_shared_context_splines_testcdf", .05),
    ]:
        directory = DATA / "artifacts/campaign" / folder
        pair = table_pair(directory / "oof.parquet", directory / "test_scores.parquet", (column,) * 2, parquet=True)
        evaluate_f42(name, demote(weighted((p01_raw, pair.transformed("logit_rank")), (1 - weight, weight)),
                                  zones["z1_z3"]))
    with np.load(public / "xiffly/models/10_xgb_freq_block/predictions.npz", allow_pickle=False) as archive:
        pair = arrays_pair(archive["oof_margin"], archive["test_margin"], len(a), len(b))
    evaluate_f42("P01_xiffly10", demote(weighted((p01_raw, pair.transformed("logit_rank")), (.9, .1)),
                                      zones["z1_z3"]))

    rare = np.zeros(len(a), dtype=bool)
    details = []
    for fold in np.unique(folds):
        held = folds == fold
        flag, cells = fit_rare_cells(train.loc[~held], y[~held].astype(bool), train.loc[held], len(a), len(b))
        rare[held] = flag
        added = flag & ~zones["z1_z3"][0][held]
        details.append({"fold": int(fold), "cells": cells, "new_rows": int(added.sum()),
                        "new_positives": int(y[held][added].sum())})
    test_rare, n_cells = fit_rare_cells(train, y.astype(bool), test, len(a), len(b))
    only_rare = rare & ~zones["z1_z3"][0]
    test_only_rare = test_rare & ~zones["z1_z3"][1]
    report["rare_cells"] = {"folds": details, "test_new_rows": int(test_only_rare.sum()), "test_cells": n_cells}
    evaluate_f42("P01_extra_cells", demote(p01_raw, (rare | zones["z1_z3"][0], test_rare | zones["z1_z3"][1])))
    softened = Pair(p01_raw.oof - .25 * only_rare, p01_raw.test - .25 * test_only_rare)
    evaluate_f42("P01_soft_extra_cells", demote(softened, zones["z1_z3"]))
    print("Rare cells:", report["rare_cells"], flush=True)

    branch = DATA / "research/final_20261130/sources/kalidenblend/predictions"
    replay_path = branch / "rishabh98_replay.npz"
    if sha256(replay_path) != "5f1c183aeaaf8be72ff111a2e5d86d3e4563f399619018b4e747c84704dece7a":
        raise ValueError("Unexpected replay version")
    with np.load(replay_path, allow_pickle=False) as replay, np.load(branch / "pairwise_source.npz", allow_pickle=False) as change:
        np.testing.assert_array_equal(replay["train_id"], a.id)
        np.testing.assert_array_equal(replay["test_id"], b.id)
        np.testing.assert_array_equal(change["test_id"], b.id)
        held = pd.Index(a.id).get_indexer(change["hold_id"])
        if (held < 0).any() or len(np.unique(held)) != len(held):
            raise ValueError("Unexpected public holdout IDs")
        hold_margin, hold_shift = change["hold_margin"], change["hold_shift"]
        truth = y[held]
        delta, bounds = paired_delta(truth, hold_margin + hold_shift, hold_margin)
        report["heldout"]["source"] = {"rows": len(held), "base_auc": roc_auc_score(truth, hold_margin),
                                       "locked_weight": float(change["weight"]), "delta": delta, "paired_95": bounds}
        direction = logit(percentile(hold_margin + hold_shift)) - logit(percentile(hold_margin))
        for name, raw_pair, zone in (("B00", b00_raw, "z1"), ("P01", p01_raw, "z1_z3")):
            guard = zones[zone][0][held]
            margin = logit(percentile(raw_pair.oof[held]))

            def park(x):
                return x - guard * (np.ptp(x) + 1)

            for weight in (.25, 1.0):
                baseline = park(margin)
                corrected = park(margin + weight * direction)
                delta, bounds = paired_delta(truth, corrected, baseline)
                deltas = []
                for fold in np.unique(folds):
                    rows = folds[held] == fold
                    deltas.append(roc_auc_score(truth[rows], corrected[rows])
                                  - roc_auc_score(truth[rows], baseline[rows]))
                report["heldout"][f"{name}_{weight}"] = {
                    "delta": delta, "paired_95": bounds, "f42_group_deltas": deltas,
                }
        stack = arrays_pair(replay["oof_margin"], replay["test_margin"], len(a), len(b))
        shifted = logit(percentile(stack.test + change["test_shift"])) - logit(percentile(stack.test))
    print("Locked pairwise holdout:", report["heldout"], flush=True)
    evaluate_f42("P01_rishabh10_diagnostic",
                 demote(weighted((p01_raw, stack.transformed("logit_rank")), (.9, .1)), zones["z1_z3"]))
    report["f42"]["P01_rishabh10_diagnostic"]["qualification"] = "Upstream F42 with level-2 seed 7; fixed-bank proxy."

    if diagnostics_dir is not None:
        archived = json.loads((OUT / "audit.json").read_text(encoding="utf-8"))["f42"]
        for variant, values in report["f42"].items():
            np.testing.assert_allclose(values["auc"], archived[variant]["auc"], atol=1e-12, rtol=0)
        run = DATA / "artifacts/campaign/cpu_final_meta"
        for name in ("bce", "pairwise"):
            pair = table_pair(run / "oof.parquet", run / "test_scores.parquet", (name,) * 2, parquet=True)
            evaluate_f42(f"J08_{name}", pair)
        (diagnostics_dir.parent / "diagnostic_oof.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return

    def csv_scores(name):
        table = pd.read_csv(SUBMISSIONS / name)
        np.testing.assert_array_equal(table.id, b.id)
        return table[TARGET].to_numpy()

    p02 = csv_scores("P02_ladder_cv_open.csv")
    h01 = csv_scores("H01_ladder_cv20.csv")
    for name, one, two in [("B00_to_P01", b00.test, p01.test), ("P01_to_P02", p01.test, p02),
                           ("B00_to_P02", b00.test, p02), ("H01_to_P02", h01, p02)]:
        report["rank_distance_test"][name] = rank_distance(one, two)
    for name, one, two in [("P01_public50", p01.test, p02), ("B00_public50", b00.test, p02)]:
        margin = .5 * (logit(percentile(one)) + logit(percentile(two)))
        path = OUT / f"{name}.csv"
        frame = pd.DataFrame({"id": b.id, TARGET: percentile(margin)})
        frame.to_csv(path, index=False)
        read = pd.read_csv(path)
        np.testing.assert_array_equal(read.id, b.id)
        assert list(read) == ["id", TARGET] and read[TARGET].between(0, 1).all()
        report.setdefault("test_only", {})[name] = {"sha256": sha256(path), "paired_oof": None,
                                                   "distance_to_P02": rank_distance(margin, p02)}
    if report["heldout"]["P01_0.25"]["paired_95"][0] > 0:
        margin = logit(percentile(p01_raw.test)) + .25 * shifted
        margin -= zones["z1_z3"][1] * (np.ptp(margin) + 1)
        path = OUT / "P03_P01_pairwise25.csv"
        pd.DataFrame({"id": b.id, TARGET: percentile(margin)}).to_csv(path, index=False)
        check = pd.read_csv(path)
        np.testing.assert_array_equal(check.id, b.id)
        assert list(check) == ["id", TARGET] and check[TARGET].between(0, 1).all()
        report["test_only"]["P03_pairwise25"] = {
            "sha256": sha256(path), "paired_oof": None, "holdout": "P01_0.25",
            "distance_to_P01": rank_distance(margin, p01.test),
            "correction_input_sha256": sha256(branch / "pairwise_source.npz"),
        }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-dir", type=Path)
    args = parser.parse_args()
    main(args.diagnostics_dir.resolve() if args.diagnostics_dir else None)
