# Credit card fraud ranking · Kaggle S6E11

**163rd on the private leaderboard · 0.94948 private ROC AUC · 0.952756855 out-of-fold ROC AUC**

A case study in fraud ranking on a synthetic, highly imbalanced tabular dataset. The project covers feature engineering, CPU and TPU experiments, cross-validation, a blend of public out-of-fold predictions, and a post-deadline audit of rejected candidates. [Competition](https://www.kaggle.com/competitions/playground-series-s6e11) · [Leaderboard](https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard)

| Candidate | OOF AUC | Public AUC | Private AUC |
|---|---:|---:|---:|
| B00 · Wide + LM and Davut, with Z1 | 0.952701795 | 0.95346 | 0.94925 |
| B01 · equal blend of four public stacks | 0.952729551 | 0.95320 | 0.94939 |
| **P01 · primary OOF candidate** | **0.952756855** | 0.95324 | **0.94948** |
| P02 · Ladder and Davut | — | **0.95393** | 0.94894 |
| P03 · P01 with a pairwise correction | holdout only | 0.95325 | **0.94948** |
| J08 pairwise · late diagnostic | 0.952753617 | 0.95313 | 0.94952 |
| P01 + 10% Rishabh · late diagnostic | 0.952767017 | 0.95321 | 0.94952 |

Kaggle evaluated **eight on-time and 31 late submissions**. The late results are diagnostics. They did not change the official ranking. [All scores and submission IDs](evidence/scores.json) · [Leaderboard record](evidence/leaderboard.json)

## The approach

The train set contains 699,960 transactions, including 11,689 frauds (1.67%). The test set contains 299,984 rows. Repeated numeric values and their digits carried signal, so we tested fold-local target encodings, additive GLMs, shallow LightGBM corrections, and several neural or language-model members. We then evaluated new members by their marginal contribution to strong frozen ensembles on a common five-fold stratified split (seed 42). [Experiments and ablations](docs/EXPERIMENTS.md)

```mermaid
flowchart LR
    A[Davut stack] -->|50%| D[Blend logit ranks]
    B[Dhan Wide Mix] -->|25%| D
    C[Sameer Nested Winner] -->|25%| D
    D --> E[Apply low-risk rules Z1 and Z3]
    E --> F[P01: OOF scores and submission ranks]
```

P01 turns each member's predictions into logit-transformed percentile ranks, averages them, and moves rows in two low-risk regions to the bottom while preserving their order. Region thresholds for each validation fold are fitted using that fold's training partition. The final ensemble uses credited public prediction pairs. The repository includes our own models and a separate CPU training route. [Protocol and limitations](docs/EXPERIMENTS.md#validation)

The private audit favored the OOF route. P02 led our public scores and finished last among our eight timely files on private. Four late variants beat P01 by **0.00002–0.00004**, three tied at the displayed precision, and 24 scored lower. The strongest adverse ablation was the hard extension of low-risk regions, which raised public AUC and cut private AUC by **0.00162**. [Postmortem](docs/EXPERIMENTS.md#private-leaderboard-audit)

![Scatter plot of public versus private AUC for all 39 submissions, highlighting P01, P03, P02, J08 pairwise and the hard zone expansion.](figures/leaderboard_transfer.png)

## Reproduce the result

Use Python **3.12** and an isolated environment. Download the three competition CSVs from Kaggle and place them in `.local/data/`. Use the companion snapshots supplied with this project for the historical prediction inputs. The underlying data and prediction files live outside Git. [Setup, source hashes and snapshot details](docs/REPRODUCE.md)

```bash
python -m pip install -r requirements.txt
python scripts/replay.py --scope p01 --data-dir .local/data --snapshot .local/replay-p01.zip --output runs/p01
python scripts/replay.py --data-dir .local/data --snapshot .local/replay-full.zip --output runs/full
```

The small replay rebuilds P01 and its train predictions. The full replay rebuilds all 39 evaluated submission rankings and checks the ensemble, batch, and final-audit metrics against the archived evidence. Kaggle public and private scores come from submission receipts. The held-back test labels remain with Kaggle.

| Where | What to find |
|---|---|
| [Experiments](docs/EXPERIMENTS.md) | Feature engineering, model families, selection, and postmortem |
| [Reproduction](docs/REPRODUCE.md) | Exact replay, local refits, notebook builds, and provenance |
| [Experiment log](docs/EXPERIMENT_LOG.ru.md) | Chronological notes in Russian, including failed attempts |
| [Evidence](evidence/) | JSON metrics, source hashes, submission checksums, and Kaggle receipts |

The upstream work includes OOF pairs from DavutKursun, Dhananjay K, Sameer Shaikh, goodpjw2008, Megayak, Masaya Kawamata, and other participants cited in the [input manifest](evidence/inputs.json). The target-first LM experiment builds on the Storyteller notebook and the S6E10 target-first approach. [DavutKursun](https://www.kaggle.com/code/davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep) · [S6E10 write-up](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683)
