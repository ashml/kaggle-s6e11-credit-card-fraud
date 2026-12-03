"""Audit saved OOF/test predictions and assemble fixed-weight S6E11 candidates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "is_fraud"
DATA = Path(__file__).resolve().parent
PUBLIC = DATA / "research" / "oof"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(scores):
    return (rankdata(scores) - 0.5) / len(scores)


def rank_pair(pair):
    return tuple(logit(percentile(scores)) for scores in pair)


def mix(pairs, weights):
    if len(pairs) != len(weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("Expected one weight per pair and a sum of one")
    return tuple(np.average(parts, weights=weights, axis=0) for parts in zip(*pairs))


def auc_influence(y, scores):
    """DeLong placement values. Takes half credit for ties."""
    pos = scores[y == 1]
    neg = scores[y == 0]
    sorted_pos, sorted_neg = np.sort(pos), np.sort(neg)
    won = (np.searchsorted(sorted_neg, pos, "left") + np.searchsorted(sorted_neg, pos, "right")) / (2 * len(neg))
    lost = 1 - (np.searchsorted(sorted_pos, neg, "left") + np.searchsorted(sorted_pos, neg, "right")) / (2 * len(pos))
    return won, lost


def paired_delta(y, candidate, anchor):
    placements = auc_influence(y, candidate)
    baseline = auc_influence(y, anchor)
    differences = [a - b for a, b in zip(placements, baseline)]
    delta = differences[0].mean()
    se = np.sqrt(sum(d.var(ddof=1) / len(d) for d in differences))
    return float(delta), [float(delta - 1.96 * se), float(delta + 1.96 * se)]


def low_risk_floor(pair, y, folds, train_risk, test_risk):
    """Audit a train-derived threshold. Preserve rank within each risk region."""
    result = [scores.copy() for scores in pair]
    checks = []
    offset = max(np.ptp(scores) for scores in pair) + 1
    for fold in np.unique(folds):
        threshold = train_risk[(folds != fold) & (y == 1)].min()
        mask = (folds == fold) & (train_risk < threshold)
        result[0][mask] -= offset
        checks.append({"fold": int(fold), "threshold": float(threshold),
                       "rows": int(mask.sum()), "fraud": int(y[mask].sum())})
    threshold = train_risk[y == 1].min()
    mask = test_risk < threshold
    result[1][mask] -= offset
    return tuple(result), {"oof_by_fold": checks, "test_threshold": float(threshold), "test_rows": int(mask.sum())}


def low_risk_rectangle(pair, y, folds, train, test):
    """Fit a zero-positive risk/velocity rectangle on each training partition."""
    risk = train.merchant_risk_score.to_numpy()
    velocity = train.velocity_score.to_numpy()

    def select(fit):
        known_safe = risk[fit & (y == 1)].min()
        chosen = (0, -np.inf, -np.inf)
        for ceiling in np.arange(2.0, 12.01, 0.5):
            eligible = fit & (velocity <= ceiling)
            positives = eligible & (y == 1)
            if not positives.any():
                continue
            cutoff = risk[positives].min()
            candidate = (int((eligible & (risk >= known_safe) & (risk < cutoff)).sum()), ceiling, cutoff)
            chosen = max(chosen, candidate)
        return known_safe, *chosen[1:]

    result = [scores.copy() for scores in pair]
    offset = max(np.ptp(scores) for scores in pair) + 1
    checks = []
    for fold in np.unique(folds):
        fit = folds != fold
        floor, ceiling, cutoff = select(fit)
        added = ~fit & (velocity <= ceiling) & (risk < cutoff) & (risk >= floor)
        result[0][added | (~fit & (risk < floor))] -= offset
        checks.append({"fold": int(fold), "velocity_max": float(ceiling), "risk_below": float(cutoff),
                       "added_rows": int(added.sum()), "added_fraud": int(y[added].sum())})
    floor, ceiling, cutoff = select(np.ones(len(y), dtype=bool))
    test_risk = test.merchant_risk_score.to_numpy()
    added = (test.velocity_score.to_numpy() <= ceiling) & (test_risk < cutoff) & (test_risk >= floor)
    result[1][added | (test_risk < floor)] -= offset
    return tuple(result), {"oof_by_fold": checks, "velocity_max": float(ceiling), "risk_below": float(cutoff),
                           "added_test_rows": int(added.sum())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--own", type=Path, help="Kaggle outputs containing oof.parquet and test_scores.parquet")
    cli.add_argument("--neural", type=Path, help="Kaggle outputs from the optional neural experiment")
    cli.add_argument("--out", type=Path, default=DATA / "artifacts" / "ensemble")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train_cols = ["id", TARGET, "merchant_risk_score", "velocity_score"]
    test_cols = ["id", "merchant_risk_score", "velocity_score"]
    train = pd.read_csv(DATA / "train.csv", usecols=train_cols)
    test = pd.read_csv(DATA / "test.csv", usecols=test_cols)
    sample = pd.read_csv(DATA / "sample_submission.csv", usecols=["id"])
    y = train[TARGET].to_numpy(np.int8)
    train_id, test_id = train.id.to_numpy(), test.id.to_numpy()
    np.testing.assert_array_equal(test_id, sample.id)
    folds = np.full(len(train), -1, dtype=np.int8)
    for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[valid] = fold
    sha = {name: sha256(DATA / name) for name in ("train.csv", "test.csv", "sample_submission.csv")}
    sources = {}

    def check_pair(name, pair, paths, dataset, alignment):
        checked = []
        for raw, ids in zip(pair, (train_id, test_id)):
            scores = np.asarray(raw, dtype=np.float64)
            if scores.shape != ids.shape or not np.isfinite(scores).all() or np.ptp(scores) == 0:
                raise ValueError(f"Invalid prediction vector for {name}")
            checked.append(scores)
        sources[name] = {
            "source": dataset, "alignment": alignment,
            "files": {str(path.relative_to(DATA) if path.is_relative_to(DATA) else path): sha256(path) for path in paths},
        }
        return tuple(checked)

    def array_pair(name, directory, filenames, dataset, alignment="Documented competition CSV order"):
        paths = [PUBLIC / directory / filename for filename in filenames]
        return check_pair(name, [np.load(path, allow_pickle=False) for path in paths], paths, dataset, alignment)

    def read_aligned(directory, read, filenames, require_target=True):
        paths = [directory / filename for filename in filenames]
        a, b = [read(path).set_index("id", verify_integrity=True) for path in paths]
        np.testing.assert_array_equal(np.sort(a.index), np.sort(train_id))
        np.testing.assert_array_equal(np.sort(b.index), np.sort(test_id))
        a, b = a.loc[train_id], b.loc[test_id]
        if require_target:
            np.testing.assert_array_equal(a[TARGET], y)
        np.testing.assert_array_equal(a.fold, folds)
        return a, b, paths

    def table_pairs(directory, names, dataset, read=pd.read_csv, filenames=("oof.csv", "test.csv"),
                    require_target=True):
        a, b, paths = read_aligned(directory, read, filenames, require_target)
        alignment = "Exact ID, label and fold checks" if require_target else "Exact ID and fold checks"
        return {
            name: check_pair(name, (a[left], b[right]), paths, dataset, alignment)
            for name, (left, right) in names.items()
        }

    def tpu_pair():
        folder = PUBLIC / "tpu"
        summary_path = folder / "k9_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        out = np.full(len(train_id), np.nan)
        query = []
        paths = [summary_path]
        for fold in range(5):
            paths_for_fold = [
                folder / "parts" / f"gpt2tf_f{fold}_{suffix}.npy"
                for suffix in ("val_idx", "oof_scores", "test_scores")
            ]
            rows, oof, test_scores = [np.load(path, allow_pickle=False) for path in paths_for_fold]
            np.testing.assert_array_equal(rows, np.flatnonzero(folds == fold))
            if oof.shape != (len(rows), summary["cfg"]["K_OOF"], 2):
                raise ValueError(f"Unexpected TPU validation shape on fold {fold}")
            if test_scores.shape != (len(test_id), summary["cfg"]["K_TEST"], 2):
                raise ValueError(f"Unexpected TPU test shape on fold {fold}")
            out[rows] = (oof[..., 1] - oof[..., 0]).mean(axis=1)
            observed = roc_auc_score(y[rows], out[rows])
            np.testing.assert_allclose(observed, summary["folds"][str(fold)]["auc_mean_llr"], atol=1e-8)
            query.append((test_scores[..., 1] - test_scores[..., 0]).mean(axis=1))
            paths.extend(paths_for_fold)
        return check_pair("davut_tpu_lm", (out, np.mean(query, axis=0)), paths,
                          "https://www.kaggle.com/code/davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep",
                          "Exact validation row indices and per-fold AUC; documented test CSV order")

    masaya = PUBLIC / "masaya"
    lm_manifest = json.loads((masaya / "manifest.json").read_text(encoding="utf-8"))
    for name in ("train.csv", "test.csv"):
        expected = lm_manifest["inputs"][name.replace(".", "_")]["sha256"]
        if sha[name] != expected:
            raise ValueError(f"Unexpected input hash in Masaya Kawamata's manifest: {name}")
    fold_path = masaya / "fold_ids.npy"
    if sha256(fold_path) != lm_manifest["inputs"]["fold_ids"]["sha256"]:
        raise ValueError("Unexpected fold artifact hash")
    np.testing.assert_array_equal(np.load(fold_path, allow_pickle=False), folds)

    pairs = {
        "wide_lm": array_pair("wide_lm", "goodpjw", ("wide_lm_stack_nested.npy", "wide_lm_stack_test.npy"),
                              "https://www.kaggle.com/datasets/goodpjw2008/s6e11-fraud-series-artifacts"),
        "dariush_stack": array_pair("dariush_stack", "pool", ("stack_oof.npy", "stack_test.npy"),
                                    "https://www.kaggle.com/code/dariushafshar/s6e11-145-oof-pairs-one-stack-lb-0-95246"),
        "megayak_lm": array_pair("megayak_lm", "lm", ("lm_oof.npy", "lm_test.npy"),
                                 "https://www.kaggle.com/datasets/megayak/s6e11-target-first-lm"),
        "megayak_mlp": array_pair("megayak_mlp", "mlp", ("mlp_oof.npy", "mlp_test.npy"),
                                  "https://www.kaggle.com/datasets/megayak/s6e11-realmlp-member"),
        "masaya_lm": array_pair("masaya_lm", "masaya", ("oof.npy", "test.npy"),
                                "https://www.kaggle.com/datasets/masayakawamata/s6e11-gpt2-target-first-oof",
                                "Training and test CSV hashes, exact fold vector"),
    }
    pairs.update(table_pairs(PUBLIC / "bizz", {
        "bizz_glm_offset": ("glmboost", "glmboost"),
        "bizz_shallow": ("lgb4", "lgb4"),
    }, "https://www.kaggle.com/datasets/bizziberri/s6e11-digit-te-shallow-trees-oof"))
    pairs.update(table_pairs(PUBLIC / "next", {
        "next_glm_offset": ("glmboost", "glmboost_refit3"),
        "next_glm_pair": ("glmboost_pair", "glmboost_pair_refit3"),
        "next_mlp": ("realmlp", "realmlp"),
    }, "https://www.kaggle.com/datasets/next2060/s6e11-next2060-oof"))
    pairs.update(table_pairs(PUBLIC / "wall", {
        "davut_stack": ("stack_all", "stack_all"),
    }, "https://www.kaggle.com/code/davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal",
        filenames=("oof_wall_stack.csv", "test_wall_stack.csv"), require_target=False))
    parquet = ("oof.parquet", "test_scores.parquet")
    if args.own:
        pairs.update(table_pairs(args.own.resolve(), {
            "own_digit_glm": ("digit_glm", "digit_glm"),
            "own_shallow_te": ("shallow_te", "shallow_te"),
            "own_glm_offset": ("glm_offset", "glm_offset"),
            "own_fixed_blend": ("fixed_blend", "fixed_blend"),
        }, "https://www.kaggle.com/code/ashml/s6e11-digit-glm-offset-oof",
            read=pd.read_parquet, filenames=parquet))
    if args.neural:
        pairs.update(table_pairs(args.neural.resolve(), {
            "own_residual_mlp": ("residual_mlp", "residual_mlp"),
        }, "https://www.kaggle.com/code/ashml/s6e11-digit-residual-mlp-oof",
            read=pd.read_parquet, filenames=parquet))
    pairs["davut_tpu_lm"] = tpu_pair()

    pairs = {name: rank_pair(pair) for name, pair in pairs.items()}
    recipes = {
        "compact": {
            "bizz_glm_offset": .15, "next_glm_offset": .15, "next_glm_pair": .15,
            "megayak_lm": .20, "masaya_lm": .20, "megayak_mlp": .075, "next_mlp": .075,
        },
        "wide_with_compact": {"wide_lm": .85, "compact": .15},
        "wide_with_tpu10": {"wide_lm": .90, "davut_tpu_lm": .10},
        "wide_with_tpu20": {"wide_lm": .80, "davut_tpu_lm": .20},
        "wide_wall_equal": {"wide_lm": .50, "davut_stack": .50},
    }
    if args.own:
        recipes.update({
            "compact_with_own": {"compact": .70, "own_fixed_blend": .30},
            "wide_with_own10": {"wide_lm": .90, "own_fixed_blend": .10},
            "wide_with_own20": {"wide_lm": .80, "own_fixed_blend": .20},
            "wide_wall_with_own10": {"wide_wall_equal": .90, "own_fixed_blend": .10},
        })
    if args.neural:
        recipes["wide_with_mlp10"] = {"wide_lm": .90, "own_residual_mlp": .10}
    if args.own and args.neural:
        recipes["own_tree_mlp"] = {"own_fixed_blend": .70, "own_residual_mlp": .30}
        recipes["wide_wall_with_own_all10"] = {"wide_wall_equal": .90, "own_tree_mlp": .10}
    for name, recipe in recipes.items():
        pairs[name] = mix([pairs[key] for key in recipe], list(recipe.values()))
    guarded = {"wide_floor": "wide_lm", "wide_tpu10_floor": "wide_with_tpu10",
               "wide_wall_floor": "wide_wall_equal"}
    if args.own and args.neural:
        guarded["wide_wall_own_floor"] = "wide_wall_with_own_all10"
    for name, parent in guarded.items():
        pairs[name], floor_audit = low_risk_floor(
            pairs[parent], y, folds, train.merchant_risk_score.to_numpy(), test.merchant_risk_score.to_numpy()
        )
    pairs["wide_wall_two_regions"], rectangle_audit = low_risk_rectangle(
        pairs["wide_wall_equal"], y, folds, train, test
    )

    anchor = pairs["wide_lm"][0]
    baseline_folds = np.array([roc_auc_score(y[folds == f], anchor[folds == f]) for f in range(5)])
    records = {}
    for name, (prediction, _) in pairs.items():
        auc = roc_auc_score(y, prediction)
        by_fold = np.array([roc_auc_score(y[folds == f], prediction[folds == f]) for f in range(5)])
        delta, interval = paired_delta(y, prediction, anchor)
        records[name] = {
            "pooled_auc": auc, "mean_fold_auc": float(by_fold.mean()), "fold_auc": by_fold.tolist(),
            "delta_vs_wide": delta, "paired_95_interval": interval,
            "fold_delta": (by_fold - baseline_folds).tolist(),
            "spearman_vs_wide": float(np.corrcoef(rankdata(anchor), rankdata(prediction))[0, 1]),
        }
        print(f"{name:22s} {auc:.7f} {delta:+.7f}  [{interval[0]:+.7f}, {interval[1]:+.7f}]")
    candidates = ["wide_lm", *recipes]
    if args.own:
        candidates.append("own_fixed_blend")
    export_train = {"id": train_id, TARGET: y, "fold": folds}
    export_test = {"id": test_id}
    for name in [*candidates, *guarded, "wide_wall_two_regions"]:
        validation, test_scores = pairs[name]
        export_train[name] = validation
        export_test[name] = test_scores
        submission = pd.DataFrame({"id": test_id, TARGET: percentile(test_scores)})
        if not submission[TARGET].between(0, 1).all():
            raise ValueError(f"Invalid submission scores for {name}")
        submission.to_csv(args.out / f"submission_{name}.csv", index=False)
    pd.DataFrame(export_train).to_parquet(args.out / "oof.parquet", index=False)
    pd.DataFrame(export_test).to_parquet(args.out / "test_scores.parquet", index=False)
    report = {
        "input_sha256": sha, "fold_sha256": hashlib.sha256(folds.tobytes()).hexdigest(),
        "metrics": records, "recipes": recipes, "sources": sources, "floor_audit": floor_audit,
        "guarded_recipes": guarded, "rectangle_audit": rectangle_audit,
        "guarded_candidate_checks": {
            name: dict(zip(("delta", "paired_95_interval"), paired_delta(y, pairs[name][0], pairs["wide_floor"][0])))
            for name in guarded if name != "wide_floor"
        },
        "rectangle_vs_floor_only": dict(zip(("delta", "paired_95_interval"), paired_delta(
            y, pairs["wide_wall_two_regions"][0], pairs["wide_wall_floor"][0]))),
        "comparison": "Fixed weights; paired intervals conditional on saved predictions, without selection or split uncertainty.",
        "public_stacks": "Meta-level cross-fitting on base OOF predictions, not nested refitting of base models.",
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
