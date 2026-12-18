"""One quick check of learned disagreement corrections around frozen P01."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from blend import TARGET, percentile, sha256
from stack_experiments import FLAGS, Pair, aligned_pair, arrays_pair, demote, evaluate, risk_zones, weighted


def fit_corrections(features, margin, y):
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), .03)
    z = (features - center) / scale
    rng = np.random.default_rng(941)
    positives = np.repeat(np.flatnonzero(y == 1), 6)
    negatives = np.flatnonzero(y == 0)
    negatives = negatives[np.argsort(margin[negatives])]
    location = np.searchsorted(margin[negatives], margin[positives])
    partner = []
    for width in (.025, .10, .30):
        radius = int(width * len(negatives))
        partner.append(negatives[rng.integers(np.maximum(0, location - radius),
                                             np.minimum(len(negatives), location + radius + 1))])
    left, right = np.tile(positives, len(partner)), np.concatenate(partner)
    pairs, gap = z[left] - z[right], margin[left] - margin[right]
    l2 = .05

    def bce_loss(p):
        coef, intercept = p[:-1], p[-1]
        scores = margin + z @ coef + intercept
        residual = (expit(scores) - y) / len(y)
        loss = np.mean(np.logaddexp(0, scores) - y * scores) + .5 * l2 * (coef @ coef)
        return loss, np.r_[z.T @ residual + l2 * coef, residual.sum()]

    def pair_loss(coef):
        scores = gap + pairs @ coef
        loss = np.logaddexp(0, -scores).mean() + .5 * l2 * (coef @ coef)
        return loss, l2 * coef - pairs.T @ expit(-scores) / len(scores)

    models = {}
    with threadpool_limits(limits=4, user_api="blas"):
        for name, objective, initial in [
            ("bce", bce_loss, np.r_[np.zeros(z.shape[1]), logit(y.mean())]),
            ("pairwise", pair_loss, np.zeros(z.shape[1])),
        ]:
            model = minimize(objective, initial, method="L-BFGS-B", jac=True,
                             options={"maxiter": 120, "gtol": 1e-8, "ftol": 1e-12})
            if not model.success:
                raise RuntimeError(f"{name}: {model.message}")
            models[name] = model.x[:z.shape[1]]
    return center, scale, models


def disagreement(pairs, anchor, split):
    scores = np.asarray([getattr(p, split) for p in pairs]).T
    base = getattr(anchor, split)
    delta = scores - base[:, None]
    rank = percentile(base)
    lo = expit((rank - .50) / .08)
    hi = expit((rank - .95) / .03)
    return np.column_stack([delta * gate[:, None] for gate in (1 - lo, lo - hi, hi)])


def build_meta_inputs(root, train, test):
    sources = {}

    def predict_pair(slug, filenames, columns=None):
        paths = [next(p for p in root.rglob(name) if slug in p.parts) for name in filenames]
        sources[slug] = {p.name: sha256(p) for p in paths}
        if columns:
            reader = pd.read_parquet if paths[0].suffix == ".parquet" else pd.read_csv
            pair = aligned_pair(*(reader(p) for p in paths), columns, train, test,
                                require_labels=paths[0].suffix == ".parquet")
        else:
            pair = arrays_pair(*(np.load(p, allow_pickle=False) for p in paths), len(train), len(test))
        return pair.transformed("logit_rank")

    wide = predict_pair("s6e11-fraud-series-artifacts", ("wide_lm_stack_nested.npy", "wide_lm_stack_test.npy"))
    davut = predict_pair("s6e11-the-0-9526-wall-who-still-adds-signal",
                         ("oof_wall_stack.csv", "test_wall_stack.csv"), ("stack_all",) * 2)
    dhan = predict_pair("s6e11-fraud-part-3-final-blend-lb-0-953", ("18_wide_mix_oof.npy", "18_wide_mix_test.npy"))
    sameer = predict_pair("s6e11-fraud-wide-pooled-stack-every-bank-found", ("oof.csv", "submission.csv"),
                          ("nested_winner", TARGET))
    own = predict_pair("s6e11-shared-token-context-splines", ("oof.parquet", "test_scores.parquet"),
                       ("offset_shared_context_splines",) * 2)
    anchor = weighted((davut, dhan, sameer), (.5, .25, .25))
    members = (wide, davut, dhan, sameer, own)
    return disagreement(members, anchor, "oof"), disagreement(members, anchor, "test"), anchor.transformed("logit_rank"), sources


def main(root=Path("/kaggle/input"), out=Path("/kaggle/working"), *, meta_inputs=None, export_features=None):
    out.mkdir(parents=True, exist_ok=True)
    data, = {p.parent for p in root.rglob("sample_submission.csv") if "playground-series-s6e11" in p.parts}
    cols = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    train = pd.read_csv(data / "train.csv", usecols=[*cols, TARGET])
    test = pd.read_csv(data / "test.csv", usecols=cols)
    np.testing.assert_array_equal(test.id, pd.read_csv(data / "sample_submission.csv", usecols=["id"]).id)
    y = train[TARGET].to_numpy(np.int8)
    split = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
    folds = np.zeros(len(y), dtype=np.int8)
    for fold, (_, valid) in enumerate(split):
        folds[valid] = fold
    train["fold"] = folds
    zones, _ = risk_zones(train, test, y, folds)

    if meta_inputs is None:
        x, q, rank_anchor, sources = build_meta_inputs(root, train, test)
    else:
        with np.load(meta_inputs, allow_pickle=False) as archive:
            x, q = archive["train_disagreement"], archive["test_disagreement"]
            rank_anchor = arrays_pair(archive["base_oof"], archive["base_test"], len(train), len(test))
        for matrix, rows in ((x, len(train)), (q, len(test))):
            if matrix.shape != (rows, 15) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid J08 feature matrix: {matrix.shape}")
        sources = {"meta_input_sha256": sha256(meta_inputs)}

    base_oof, base_test = rank_anchor.oof, rank_anchor.test
    if export_features is not None:
        with export_features.open("xb") as handle:
            np.savez_compressed(handle, train_disagreement=x, test_disagreement=q, base_oof=base_oof, base_test=base_test)
    held = {name: np.empty(len(y)) for name in ("bce", "pairwise")}
    query = {name: [] for name in held}
    base_rank = demote(Pair(base_oof, base_test), zones["z1_z3"])
    control = evaluate(base_rank.oof, base_rank.oof, y, folds, train.cvv_retry_count.to_numpy())
    np.testing.assert_allclose(control["auc"], .9527454277981238, atol=2e-10, rtol=0)
    for fold, (fit, valid) in enumerate(split):
        center, scale, coefs = fit_corrections(x[fit], base_oof[fit], y[fit])
        for name, coef in coefs.items():
            held[name][valid] = np.clip(((x[valid] - center) / scale) @ coef, -.12, .12)
            query[name].append(np.clip(((q - center) / scale) @ coef, -.12, .12))
        print(f"Fold {fold} finished", flush=True)
    scores = train[["id", TARGET, "fold"]].copy()
    test_scores = test[["id"]].copy()
    report = {"control": control["auc"], "sources": sources, "metrics": {},
              "qualification": "Meta-layer F42, reused precomputed public base OOF with shared training rows."}
    for name, correction in held.items():
        pair = demote(Pair(base_oof + .25 * correction, base_test + .25 * np.mean(query[name], axis=0)),
                      zones["z1_z3"])
        scores[name], test_scores[name] = pair.oof, pair.test
        report["metrics"][name] = evaluate(pair.oof, base_rank.oof, y, folds, train.cvv_retry_count.to_numpy())
        print(name, report["metrics"][name]["auc"], report["metrics"][name]["paired_95"], flush=True)
    scores.to_parquet(out / "oof.parquet", index=False)
    test_scores.to_parquet(out / "test_scores.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
