"""S6E11 compact target-first GPT-2 experiment on Kaggle TPU."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tokenizers import Tokenizer

from storyteller import Texts, Trainer, fetch, fit, gpt2_random, load_base, log, pooled, score_rows, to_host

TARGET = "is_fraud"
SOURCE = "https://www.kaggle.com/code/davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep"
FORMAT_VERSION = "compact-aliases-v1"
ALIASES = {
    "amount_usd": "amount", "hours_since_last_txn": "gap", "txn_count_last_24h": "txns",
    "distance_from_home_km": "distance", "card_age_months": "card age", "customer_age": "age",
    "account_balance_usd": "balance", "cvv_retry_count": "cvv", "velocity_score": "velocity",
    "time_of_day_hour": "hour", "day_of_week": "day", "merchant_risk_score": "merchant risk",
    "prior_disputes": "disputes", "merchant_category": "category", "card_type": "card",
    "auth_method": "auth", "channel": "channel", "device_type": "device",
    "is_foreign_transaction": "foreign", "is_new_merchant": "new merchant", "used_vpn": "vpn",
    "ip_country_mismatch": "ip mismatch", "billing_shipping_mismatch": "shipping mismatch",
    "is_ai_generated_scam_attempt": "ai scam",
}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def competition_paths(root):
    train_path, = (p for p in root.rglob("train.csv") if "playground-series-s6e11" in str(p))
    orig_path, = root.rglob("credit_card_fraud_2026.csv")
    return train_path, train_path.with_name("test.csv"), orig_path


def binary_labels(table):
    labels = pd.to_numeric(table[TARGET])
    if not labels.isin((0, 1)).all():
        raise ValueError("Expected binary labels")
    return labels.to_numpy(np.int8)


def make_texts(train, test, original, tokenizer):
    frame = pd.concat([table[list(ALIASES)] for table in (train, test, original)], ignore_index=True)
    frame = frame.rename(columns=ALIASES)
    target_fragments = np.zeros(len(frame), dtype=np.int8)
    target_fragments[len(train) + len(test):] = binary_labels(original)
    texts = Texts(frame, target_fragments, frame.columns, tokenizer)
    texts.set_label_frags(target_fragments)
    rows = np.random.default_rng(42).choice(len(frame), 48, replace=False)
    orders = np.argsort(np.random.default_rng(43).random((len(rows), texts.nf)), axis=1)
    for label in (0, 1):
        ids, lengths = texts.label_first(rows, orders, label)
        for row, order, seq, size in zip(rows, orders, ids, lengths):
            fields = [f"{frame.columns[col]}={frame.iat[row, col]}" for col in order]
            text = "; ".join([f"{TARGET}={label}", *fields])
            expected = tokenizer.encode(text, add_special_tokens=False).ids + [50256]
            if texts.vocab[seq[:size]].tolist() != expected:
                raise ValueError("Fragment tokenization changed the full row encoding")
    log("compact tokenizer round-trip passed")
    return texts


def scores_from_orders(classes):
    mean, marginal = pooled(classes)
    return {
        "lm_mean": mean, "lm_marginal": marginal,
        "lm_mean4": pooled(classes[:, :min(4, classes.shape[1])])[0],
    }


def main(smoke=False):
    import jax

    if not any(device.platform == "tpu" for device in jax.devices()):
        raise RuntimeError(f"Expected a TPU, got {jax.devices()}")
    start = time.monotonic()
    root = Path("/kaggle/input")
    out = Path("/kaggle/working")
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    paths = competition_paths(root)
    train, test, original = (pd.read_csv(path, dtype=str) for path in paths)
    original = original.drop(columns="transaction_id")
    if set(train) != set(ALIASES) | {"id", TARGET} or set(test) != set(ALIASES) | {"id"}:
        raise ValueError("Unexpected competition features")
    sample = pd.read_csv(paths[1].with_name("sample_submission.csv"), usecols=["id"], dtype=str)
    if not test.id.equals(sample.id) or not train.id.is_unique or not test.id.is_unique:
        raise ValueError("Unexpected row IDs")
    y_full = binary_labels(train)
    fold_full = np.empty(len(train), dtype=np.int8)
    for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y_full, y_full)):
        fold_full[valid] = fold
    folds = fold_full
    if smoke:
        subset = np.sort(np.r_[
            np.flatnonzero(y_full == 1)[:200],
            np.random.default_rng(130).choice(np.flatnonzero(y_full == 0), 5800, replace=False),
        ])
        train, folds = train.iloc[subset].reset_index(drop=True), fold_full[subset]
        test = test.iloc[:1000]
        original = original.iloc[:2500]
    y = binary_labels(train) if smoke else y_full
    tokenizer_path = fetch("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    texts = make_texts(train, test, original, tokenizer)
    if smoke:
        n_head = 2
        initial = gpt2_random(len(texts.vocab), texts.L, seed=25)
    else:
        n_head = 12
        initial = load_base("gpt2", texts.vocab, texts.L)
    trainer = Trainer(n_head, texts.nf + 1)
    order_count = 2 if smoke else 16
    batch, score_batch = (64, 64) if smoke else (128, 512)
    epochs, replica_epochs = (1, 1) if smoke else (7, 20)
    train_rows = np.arange(len(train))
    test_rows = np.arange(len(train), len(train) + len(test))
    original_rows = np.arange(len(train) + len(test), len(train) + len(test) + len(original))

    def replica_batch(indices, rng):
        order = np.argsort(rng.random((len(indices), texts.nf + 1)), axis=1).astype(np.int32)
        return texts.great(original_rows[indices], order)

    replica, history = fit(trainer, initial, replica_batch, len(original), replica_epochs, batch,
                           1e-4, 30 if smoke else 100, 1125, "original")
    initial = to_host(replica)
    del replica
    oof = pd.DataFrame({"id": train.id.astype(int), TARGET: y, "fold": folds})
    query_members = {}
    summary = {
        "experiment": "LM02-SMOKE" if smoke else "LM02",
        "format": FORMAT_VERSION, "source": SOURCE, "devices": [str(d) for d in jax.devices()],
        "inputs": {p.name: digest(p) for p in paths},
        "tokenizer_sha256": digest(tokenizer_path),
        "fold_sha256": hashlib.sha256(fold_full.tobytes()).hexdigest(),
        "epochs": epochs, "orders": order_count, "replica_history": history, "fold_metrics": {},
    }
    for fold in ([0] if smoke else range(5)):
        fit_rows, validation = train_rows[folds != fold], train_rows[folds == fold]

        def train_batch(indices, rng):
            rows = fit_rows[indices]
            order = np.argsort(rng.random((len(rows), texts.nf)), axis=1).astype(np.int32)
            return texts.label_first(rows, order, y[rows])

        parameters, train_history = fit(trainer, initial, train_batch, len(fit_rows), epochs, batch,
                                        1e-4, 30 if smoke else 300, 1125 + fold, f"fold{fold}")
        oof_classes = score_rows(trainer, parameters, texts, validation, order_count, score_batch, 100 + fold)
        test_classes = score_rows(trainer, parameters, texts, test_rows, order_count, score_batch, 200 + fold)
        held_scores, test_scores = scores_from_orders(oof_classes), scores_from_orders(test_classes)
        del parameters, oof_classes, test_classes
        if any(not np.isfinite(x).all() for x in (*held_scores.values(), *test_scores.values())):
            raise ValueError(f"Invalid scores on fold {fold}")
        metrics = {"roc_auc": {}, "train": train_history, "rows": int(len(validation))}
        for name, prediction in held_scores.items():
            oof.loc[validation, name] = prediction
            query_members.setdefault(name, []).append(test_scores[name])
            metrics["roc_auc"][name] = roc_auc_score(y[validation], prediction)
        summary["fold_metrics"][fold] = metrics
        np.savez_compressed(parts / f"fold_{fold}.npz", validation_id=train.id.iloc[validation].astype(int),
                            test_id=test.id.astype(int), **{
                                **{f"oof_{key}": value for key, value in held_scores.items()},
                                **{f"test_{key}": value for key, value in test_scores.items()},
                            })
        (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"fold={fold} metrics={metrics['roc_auc']}")
    summary["seconds"] = time.monotonic() - start
    if not smoke:
        if oof.isna().any().any() or any(len(scores) != 5 for scores in query_members.values()):
            raise ValueError("Incomplete TPU OOF")
        test_frame = pd.DataFrame({"id": test.id.astype(int)})
        for name, per_fold in query_members.items():
            test_frame[name] = np.mean(per_fold, axis=0)
        oof.to_parquet(out / "oof.parquet", index=False)
        test_frame.to_parquet(out / "test_scores.parquet", index=False)
        summary["pooled_auc"] = {name: roc_auc_score(y, oof[name]) for name in query_members}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
