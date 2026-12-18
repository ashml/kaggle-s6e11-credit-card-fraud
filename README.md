# Credit card fraud ranking · Kaggle S6E11

**J08 Pairwise · 0.952753617 OOF ROC AUC · 0.94952 private ROC AUC**

I built a pairwise ranking model that learns when to correct a fraud ensemble based on disagreement between its members. I also trained separate fraud models on the raw transaction features and tested which of their signals improved a strong ensemble. Kaggle scored J08 privately after the deadline. The official entry scored **0.94948 private AUC**. [Competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Kaggle scores](evidence/scores.json)

| Candidate | OOF AUC | Private AUC | Role |
|---|---:|---:|---|
| **J08 Pairwise** | **0.952753617** | **0.94952** | My learned ranking model, scored after the deadline |
| P01 | 0.952756855 | 0.94948 | Fixed-weight fallback in this case study and the official scoring submission |
| My standalone tree + MLP blend | 0.950493266 | 0.94756 | Best private result using only models I trained from raw features |

## My model

The train set contains 699,960 synthetic transactions, of which 11,689 are frauds. My J03 model used a GLM with a four-leaf LightGBM correction. Its features included smoothed target encodings for recurring numeric values and their digits, shared numeric-token encodings, conditional ranks, and splines. J03 reached **0.951095 OOF AUC** before normalization. I used its predictions as one of five inputs to J08. Four inputs came from credited public stacks. [Feature experiments](docs/EXPERIMENTS.md#experiment-map) · [J03 metrics](evidence/campaign/cpu_joint_structured.json)

```mermaid
flowchart LR
    A[My J03 GLM with shallow boosting] --> C[Disagreements in three risk bands]
    B[Four public OOF prediction pairs] --> C
    C --> D[Train pairwise correction on five folds]
    D --> E[Apply bounded correction and low-risk rules]
    E --> F[J08 test ranking]
```

J08 starts from a fixed blend and measures how far each model's rank differs from it in low, middle, and high risk ranges. On each training partition, it pairs frauds with non-frauds near the same baseline rank and fits a regularized logistic ranking loss. The learned score adds a bounded correction before the low-risk rules are applied. I compared this objective with binary cross-entropy using the same inputs. [J08 implementation](cpu_final_meta.py) · [Validation and ablations](docs/EXPERIMENTS.md#learned-ranking-with-j08)

Compared with its fixed input blend, J08 Pairwise gained **+0.00000819 OOF** on 3 of 5 folds, with a paired interval crossing zero. Its private AUC beat P01 by **+0.00004** at Kaggle's reported precision. The comparison uses a fixed bank of base OOF predictions. [J08 audit](evidence/campaign/cpu_final_meta.json) · [Submission receipts](evidence/kaggle_receipts.json)

## Why I kept P01

P01 averaged the logit ranks of three public prediction pairs with fixed weights of **50% Davut, 25% Dhan Wide Mix, and 25% Sameer**, then applied fold-fitted low-risk rules. It beat the earlier B00 blend by **+0.00005506 OOF** on all five folds and all five ID blocks. This made it a strong fallback with fewer fitted parameters and a reproducible OOF score. Before the deadline, J08 had no clear OOF advantage over P01. Kaggle's selected finals were **P01 (0.94948)** and **B00 (0.94925)**. J08 was evaluated in the late audit. [Final selection](evidence/final_selection.json) · [OOF audit](evidence/final_audit.json)

## Reproduce J08 on CPU

Use Python **3.12** in an isolated environment. Put the three official competition CSVs in `.local/data/` and download `j08-meta-inputs.npz` to `.local/`. The archive contains the frozen meta-features. The script trains both corrections, regenerates the predictions and checks them against the historical evidence. [J08 release](https://github.com/ashml/kaggle-s6e11-credit-card-fraud/releases/tag/v1.1.0) · [Reproduction guide](docs/REPRODUCE.md)

```bash
python -m pip install -r requirements.txt
python scripts/refit.py j08 --data-dir .local/data --j08-features .local/j08-meta-inputs.npz --output runs/j08
```

The guide also covers training the standalone GLM + LightGBM blend from raw data, replaying P01, and the 39-file audit. [Experiment log in Russian](docs/EXPERIMENT_LOG.ru.md) · [Input provenance](evidence/inputs.json)
