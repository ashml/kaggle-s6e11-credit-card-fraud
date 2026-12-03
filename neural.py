"""CPU neural branch for the S6E11 Kaggle job."""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits


class AdditiveResidual(nn.Module):
    def __init__(self, columns, base_log_odds):
        super().__init__()
        self.linear = nn.Linear(columns, 1)
        self.residual = nn.Sequential(
            nn.Linear(columns, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.12),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, base_log_odds)
        nn.init.zeros_(self.residual[-1].bias)
        nn.init.normal_(self.residual[-1].weight, std=0.001)

    def forward(self, x):
        return (self.linear(x) + self.residual(x)).flatten()


def neural_predictions(features, y, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    training = features[0]
    center = training.mean(axis=0)
    scale = np.maximum(training.std(axis=0), 1e-3)
    xa, xb, xt = [
        torch.from_numpy(np.clip((x - center) / scale, -8, 8))
        for x in features
    ]
    ya = torch.from_numpy(y.astype(np.float32))
    rate = y.mean()
    model = AdditiveResidual(xa.shape[1], np.log(rate / (1 - rate)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015)
    snapshots = []
    for epoch in range(6):
        model.train()
        if epoch == 4:
            optimizer.param_groups[0]["lr"] = 0.0006
        for batch in torch.randperm(len(xa)).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = binary_cross_entropy_with_logits(model(xa[batch]), ya[batch])
            loss.backward()
            optimizer.step()
        if epoch >= 2:
            model.eval()
            with torch.inference_mode():
                snapshots.append([
                    torch.cat([model(chunk) for chunk in x.split(8192)]).numpy()
                    for x in (xb, xt)
                ])
    return [np.mean(scores, axis=0) for scores in zip(*snapshots)]


def train_neural_models(raw, values, coarse, y, a, b, test_ids, threads):
    from train import make_training_views

    _, features = make_training_views(raw, values, coarse, y, a, b, test_ids)
    return {"residual_mlp": neural_predictions(features, y[a], seed=2026)}
