"""Freeze the S6E11 batch recipes independently of public leaderboard feedback."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from blend import DATA, PUBLIC, TARGET, percentile, sha256
from stack_experiments import FLAGS, Pair, aligned_pair, arrays_pair, demote, evaluate, risk_zones, weighted

OUT = DATA / "artifacts/submissions_20261129"


def main():
    root = DATA / "artifacts/ensemble"
    a, b = (pd.read_parquet(root / file) for file in ("oof.parquet", "test_scores.parquet"))
    cols = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    x = pd.read_csv(DATA / "train.csv", usecols=[*cols, TARGET])
    q = pd.read_csv(DATA / "test.csv", usecols=cols)
    sample = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"])
    np.testing.assert_array_equal(a.id, x.id)
    np.testing.assert_array_equal(a[TARGET], x[TARGET])
    np.testing.assert_array_equal(b.id, q.id)
    np.testing.assert_array_equal(b.id, sample.id)
    y, folds = a[TARGET].to_numpy(), a.fold.to_numpy()
    zones, _ = risk_zones(x, q, y, folds)
    raw_anchor = Pair(a.wide_wall_equal.to_numpy(), b.wide_wall_equal.to_numpy())
    target = a.wide_wall_floor.to_numpy()
    control = demote(raw_anchor, zones["z1"])
    np.testing.assert_array_equal(np.argsort(control.oof), np.argsort(target))
    members, inputs = {}, {}
    public = DATA / "research/public_refresh_20261126"
    refresh = PUBLIC / "oof_refresh"

    def add(name, pair, paths, source):
        members[name] = pair.transformed("logit_rank")
        inputs[name] = {"source": source, "sha256": {str(p.relative_to(DATA)): sha256(p) for p in paths},
                        "auc": roc_auc_score(y, pair.oof)}

    def arrays(name, paths, source):
        pair = arrays_pair(*(np.load(p, allow_pickle=False) for p in paths), len(a), len(b))
        add(name, pair, paths, source)

    def tables(name, paths, columns, source, parquet=False):
        reader = pd.read_parquet if parquet else pd.read_csv
        pair = aligned_pair(*(reader(p) for p in paths), columns, a, b, require_labels=parquet)
        add(name, pair, paths, source)

    arrays("wide", [PUBLIC / "goodpjw" / f"wide_lm_stack_{k}.npy" for k in ("nested", "test")],
           "https://www.kaggle.com/code/goodpjw2008/s6e11-part-12-wide-stack-2nd-lm-lb-0-95298")
    tables("davut", [PUBLIC / "wall" / f"{k}_wall_stack.csv" for k in ("oof", "test")],
           ("stack_all", "stack_all"), "https://www.kaggle.com/code/davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal")
    for name in ("stack", "mix"):
        arrays(f"dhan_{name}", [public / "dhan/predictions/oof" / f"18_wide_{name}_{k}.npy"
                               for k in ("oof", "test")],
               "https://www.kaggle.com/code/dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953")
    tables("sameer", [refresh / "sameer" / p for p in ("oof.csv", "submission.csv")],
           ("nested_winner", TARGET), "https://www.kaggle.com/code/sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found")
    xp = public / "xiffly/models/10_xgb_freq_block/predictions.npz"
    with np.load(xp, allow_pickle=False) as archive:
        xiffly = arrays_pair(archive["oof_margin"], archive["test_margin"], len(a), len(b))
    add("xiffly", xiffly, [xp], "https://www.kaggle.com/datasets/xiffly/s6e11-eleven-models-oof-0-951227")
    own = DATA / "artifacts/campaign/cpu_joint_structured/normalized"
    tables("j03", [own / name for name in ("oof.parquet", "test_scores.parquet")],
           ("offset_shared_context_splines_testcdf",) * 2, "J03 full BPE/conditional ranks/splines with fold-test CDF",
           parquet=True)
    members["b00_pre_zone"] = raw_anchor
    for label, folder, column in [
        ("j04", "cpu_transfer_windows", "linear_control"),
        ("j05", "cpu_transfer_pairwise", "residual_bce"),
        ("j06", "cpu_transfer_teacher", "offset_teacher"),
    ]:
        directory = DATA / "artifacts/campaign" / folder
        tables(label, [directory / p for p in ("oof.parquet", "test_scores.parquet")], (column, column),
               directory.name, parquet=True)

    recipes = {
        "B01": ("z1_z3", {"wide": .25, "davut": .25, "dhan_stack": .25, "sameer": .25}),
        "B02_xiffly10": ("z1", {"b00_pre_zone": .9, "xiffly": .1}),
        "B03_public20": ("z1", {"b00_pre_zone": .8, "dhan_mix": .1, "sameer": .1}),
        "P01_open_stacks": ("z1_z3", {"davut": .5, "dhan_mix": .25, "sameer": .25}),
        "B04_own_j03_10": ("z1", {"b00_pre_zone": .9, "j03": .1}),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}

    def emit(name, margin, weights, zone, score=None):
        path = OUT / f"{name}.csv"
        pd.DataFrame({"id": b.id, TARGET: percentile(margin)}).to_csv(path, index=False)
        table = pd.read_csv(path)
        np.testing.assert_array_equal(table.id, sample.id)
        if not table.id.is_unique or not table[TARGET].between(0, 1).all():
            raise ValueError(f"Invalid submission: {path}")
        results[name] = {"path": str(path.relative_to(DATA)), "sha256": sha256(path), "weights": weights,
                         "zone": zone, "metrics": score}
        print(name, "test-only" if score is None else f"{score['auc']:.9f} {score['delta']:+.9f} "
              f"{score['wins']}/5", flush=True)

    for name, (zone, weights) in recipes.items():
        pair = demote(weighted([members[k] for k in weights], list(weights.values())), zones[zone])
        score = evaluate(pair.oof, target, y, folds, x.cvv_retry_count.to_numpy())
        if name == "B01":
            np.testing.assert_allclose(score["auc"], .952729551077, rtol=0, atol=5e-10)
        emit(name, pair.test, weights, zone, score)

    ladder_path = PUBLIC / "ladder_cv/submission_cv.csv"
    ladder = pd.read_csv(ladder_path).set_index("id", verify_integrity=True)
    np.testing.assert_array_equal(np.sort(ladder.index), np.sort(b.id))
    numbers = ladder.loc[b.id, TARGET].to_numpy()
    if not np.isfinite(numbers).all():
        raise ValueError("Invalid Ladder scores")
    test_members = {name: pair.test for name, pair in members.items()}
    test_members["ladder_v7_cv"] = logit(percentile(numbers))
    inputs["ladder_v7_cv"] = {
        "source": "https://www.kaggle.com/code/goodpjw2008/s6e11-lm-ladder-ladder-meets-stack-lb-0-95432",
        "sha256": {str(ladder_path.relative_to(DATA)): sha256(ladder_path)},
        "paired_oof": None,
        "author_reported_public": .95379,
        "author_reported_oof_replay": .952664,
    }
    for name, zone, weights in [
        ("P02_ladder_cv_open", "z1_z3", {"ladder_v7_cv": 2 / 3, "davut": 1 / 3}),
        ("H01_ladder_cv20", "z1", {"b00_pre_zone": .8, "ladder_v7_cv": .2}),
    ]:
        margin = np.average([test_members[k] for k in weights], axis=0, weights=list(weights.values()))
        margin -= zones[zone][1] * (np.ptp(margin) + 1)
        emit(name, margin, weights, zone)

    diagnostics = {}
    for name in ("j04", "j05", "j06"):
        pair = demote(weighted((raw_anchor, members[name]), (.9, .1)), zones["z1"])
        diagnostics[name] = evaluate(pair.oof, target, y, folds, x.cvv_retry_count.to_numpy())
    report = {"baseline_auc": roc_auc_score(y, target), "inputs": inputs, "candidates": results,
              "transfer_diagnostics_at_10_percent": diagnostics}
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
