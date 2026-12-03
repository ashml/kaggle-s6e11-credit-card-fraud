"""Fold-safe transfers of asymmetric windows, pairwise loss, and a source teacher."""

from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import logit

from cpu_features import numeric_histogram
from cpu_joint_glm import CATEGORIES, build_joint_views, structured_parts
from glm_v2 import boost, standardized_margins
from train import FLOATS, SEED, TARGET, encoding_columns

WINDOWS = (250, 2000)


def asymmetric_windows(values, y, fit, query):
    prior = y[fit].mean()
    columns = []
    for name in FLOATS:
        codes = values[name]
        count, positive = numeric_histogram(codes, fit, y[fit])
        n = np.r_[0, np.cumsum(count)]
        p = np.r_[0., np.cumsum(positive)]
        for mass in WINDOWS:
            left = np.minimum(np.arange(len(count)), np.searchsorted(n, n[:-1] - mass, side="left"))
            right = np.searchsorted(n, n[1:] + mass, side="right") - 1
            ls, ln = p[:-1] - p[left], n[:-1] - n[left]
            rs, rn = p[right] - p[1:], n[right] - n[1:]
            center = logit((ls + rs + 60 * prior) / (ln + rn + 60)) - logit(prior)
            slope = logit((rs + 50 * prior) / (rn + 50)) - logit((ls + 50 * prior) / (ln + 50))
            columns.extend((center[codes[query]], slope[codes[query]]))
    return np.column_stack(columns).astype(np.float32)


def tree_inputs(raw, dense, rows):
    return [np.column_stack((raw[index], block)) for index, block in zip(rows, dense)]


def scaled_inputs(features):
    center = features[0].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(features[0].std(axis=0, dtype=np.float64), 0.03).astype(np.float32)
    return [(x - center) / scale for x in features]


def fit_windows(raw, values, context, y, fit, valid, test, threads):
    rows = (fit, valid, test)
    encoded, smooth = structured_parts(raw, values, context, y, rows,
                                       lambda a, b: asymmetric_windows(values, y, a, b))
    width = 2 * len(FLOATS) * len(WINDOWS)
    variants = {
        name: [np.column_stack((block[:, cols], spline)) for block, spline in zip(encoded, smooth)]
        for name, cols in (("control", slice(None, -width)), ("windows", slice(None)))
    }
    result = {}
    for name, dense in variants.items():
        start = monotonic()
        margins = standardized_margins(dense, y[fit], threads)
        features = scaled_inputs(tree_inputs(raw, dense, rows))
        result[f"glm_{name}"] = margins[1:]
        result[f"offset_{name}"] = boost(features, margins, y[fit], threads)
        result[f"linear_{name}"] = boost(features, margins, y[fit], threads, linear_tree=True)
        print(f"{name} completed seconds={monotonic() - start:.1f}", flush=True)
    return result


def fit_pairwise_networks(features, margins, y, threads):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits, softplus

    from neural import AdditiveResidual

    torch.set_num_threads(threads)
    x_fit, x_valid, x_test = [torch.from_numpy(np.clip(x, -8, 8)) for x in scaled_inputs(features)]
    base_fit, base_valid, base_test = [torch.from_numpy(x.astype(np.float32)) for x in margins]
    target = torch.from_numpy(y.astype(np.float32))
    result = {}
    for name in ("bce", "pairwise", "hybrid"):
        torch.manual_seed(SEED)
        shuffle = torch.Generator().manual_seed(SEED + 1)
        pairs = torch.Generator().manual_seed(SEED + 2)
        model = AdditiveResidual(x_fit.shape[1], 0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)
        epochs = 8
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
        predictions = []
        for epoch in range(epochs):
            model.train()
            batch_losses = []
            for rows in torch.randperm(len(y), generator=shuffle).split(4096):
                scores = base_fit[rows] + model(x_fit[rows])
                truth = target[rows]
                loss = binary_cross_entropy_with_logits(scores, truth)
                if name != "bce":
                    positive, negative = scores[truth == 1], scores[truth == 0]
                    if len(positive) and len(negative):
                        pos = torch.randint(len(positive), (4096,), generator=pairs)
                        neg = torch.randint(len(negative), (4096,), generator=pairs)
                        pair_loss = softplus(negative[neg] - positive[pos]).mean()
                        loss = pair_loss if name == "pairwise" else loss + 0.1 * pair_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                batch_losses.append(loss.detach())
            schedule.step()
            print(f"{name} epoch={epoch + 1} train_loss={torch.stack(batch_losses).mean().item():.6f}", flush=True)
            if epoch >= 5:
                model.eval()
                with torch.inference_mode():
                    predictions.append([
                        (offset + torch.cat([model(part) for part in x.split(8192)])).numpy()
                        for x, offset in ((x_valid, base_valid), (x_test, base_test))
                    ])
        result[f"residual_{name}"] = [np.mean(part, axis=0) for part in zip(*predictions)]
    return result


def fit_pairwise(raw, values, context, y, fit, valid, test, threads):
    rows = (fit, valid, test)
    encoded, smooth = structured_parts(raw, values, context, y, rows)
    dense = [np.column_stack(blocks) for blocks in zip(encoded, smooth)]
    margins = standardized_margins(dense, y[fit], threads)
    features = tree_inputs(raw, dense, rows)
    return {"glm_control": margins[1:], **fit_pairwise_networks(features, margins, y[fit], threads)}


def fit_attention(raw, values, context, y, fit, valid, test, threads):
    """Train a small attention model on one token per numeric field plus the remaining features."""
    import torch
    from torch import nn
    from torch.nn.functional import binary_cross_entropy_with_logits

    rows = (fit, valid, test)
    encoded, smooth = structured_parts(raw, values, context, y, rows)
    dense = [np.column_stack(blocks) for blocks in zip(encoded, smooth)]
    margins = standardized_margins(dense, y[fit], threads)
    features = tree_inputs(raw, dense, rows)
    names = encoding_columns(values)
    original = list(values)
    groups = [
        [original.index(field)] + [
            raw.shape[1] + index for index, name in enumerate(names)
            if "__" not in name and (name == field or name.endswith((f"_{field}", f":{field}")))
        ] for field in FLOATS
    ]
    used = {column for group in groups for column in group}
    groups.append([column for column in range(features[0].shape[1]) if column not in used])

    class AttentionResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = nn.ModuleList(nn.Linear(len(group), 24) for group in groups)
            self.attention = nn.TransformerEncoderLayer(
                d_model=24, nhead=4, dim_feedforward=48, dropout=0.1, activation="gelu", batch_first=True,
            )
            self.output = nn.Linear(24, 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, x):
            tokens = torch.stack([layer(x[:, group]) for group, layer in zip(groups, self.projections)], dim=1)
            return self.output(self.attention(tokens).mean(dim=1)).squeeze(-1)

    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED + 1)
    fit_x, valid_x, test_x = [torch.from_numpy(np.clip(m, -8, 8)) for m in scaled_inputs(features)]
    base_fit, base_valid, base_test = [torch.from_numpy(m.astype(np.float32)) for m in margins]
    target = torch.from_numpy(y[fit].astype(np.float32))
    model = AttentionResidual()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 6, eta_min=0.0001)
    snapshots = []
    for epoch in range(6):
        model.train()
        for batch in torch.randperm(len(fit), generator=shuffle).split(4096):
            residual = model(fit_x[batch])
            loss = binary_cross_entropy_with_logits(base_fit[batch] + residual, target[batch])
            loss = loss + 0.005 * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        schedule.step()
        print(f"attention epoch={epoch + 1} final_batch_loss={loss.item():.6f}", flush=True)
        if epoch >= 3:
            model.eval()
            with torch.inference_mode():
                snapshots.append([
                    torch.cat([model(part) for part in x.split(4096)]).numpy() for x in (valid_x, test_x)
                ])
    correction = [np.mean(part, axis=0) for part in zip(*snapshots)]
    return {
        "glm_control": margins[1:],
        "attention": [base.numpy() + add for base, add in zip((base_valid, base_test), correction)],
        "attention_shrink": [base.numpy() + 0.5 * add for base, add in zip((base_valid, base_test), correction)],
    }


def source_margin(data, source):
    from catboost import CatBoostClassifier

    features = list(data.columns)
    dtypes = data.dtypes.to_dict()
    dtypes.update((name, np.int8) for name in data.select_dtypes(include="bool").columns)
    original = source[features].astype(dtypes)
    incoming = data.astype(dtypes, copy=False)
    table_hash = pd.util.hash_pandas_object(incoming, index=False)
    retain = ~pd.util.hash_pandas_object(original, index=False).isin(table_hash)
    original = original.loc[retain].copy()
    labels = pd.to_numeric(source.loc[retain, TARGET]).to_numpy()
    if not np.array_equal(np.unique(labels), [0, 1]) or original.isna().any().any():
        raise ValueError("Unexpected original fraud labels or features")
    teacher = CatBoostClassifier(iterations=600, depth=4, learning_rate=0.04,
                                 l2_leaf_reg=8, random_seed=SEED, verbose=False,
                                 allow_writing_files=False, thread_count=4, cat_features=list(CATEGORIES))
    teacher.fit(original, labels.astype(np.int8))
    print(f"Original teacher: rows={len(original)} positives={int(labels.sum())} "
          f"exact-X overlaps removed={int((~retain).sum())}", flush=True)
    return teacher.predict(incoming, prediction_type="RawFormulaVal").astype(np.float32)


def build_source_views(data, n_train, data_dir, tokenizer_path):
    files = list(Path("/kaggle/input").rglob("credit_card_fraud_2026.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one source fraud CSV, found {len(files)}")
    raw, values, context = build_joint_views(data, n_train, data_dir, tokenizer_path)
    teacher = source_margin(data, pd.read_csv(files[0]))
    return raw, values, (context, teacher)


def fit_teacher(raw, values, context, y, fit, valid, test, threads):
    original_context, teacher = context
    rows = (fit, valid, test)
    encoded, smooth = structured_parts(raw, values, original_context, y, rows)
    dense = [np.column_stack(blocks) for blocks in zip(encoded, smooth)]
    enriched = [np.column_stack((x, teacher[row])) for x, row in zip(dense, rows)]
    result = {}
    for name, features in (("control", dense), ("teacher", enriched)):
        margins = standardized_margins(features, y[fit], threads)
        result[f"glm_{name}"] = margins[1:]
        result[f"offset_{name}"] = boost(tree_inputs(raw, features, rows), margins, y[fit], threads)
    return result
