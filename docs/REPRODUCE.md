# Reproduction guide

## What is reproducible

| Route | Inputs | Verification |
|---|---|---|
| **Public J08 refit** | Official CSVs and GitHub release asset `j08-meta-inputs.npz` | Train both learned corrections, compare OOF AUC, and check submission rank hashes |
| Public P01 replay | Official CSVs and GitHub release asset `p01-pre-zone.npz` | Pooled and fold AUC within `1e-12`, identical order and ties on all test IDs |
| P01 component replay | Official CSVs and historical `replay-p01.zip` | Rebuild the 50/25/25 blend from the three original OOF/test pairs and verify the same result |
| Full candidate replay | Official CSVs and `replay-full.zip` | OOF metrics and exact rankings for all 39 scored candidates |
| Standalone CPU fit | Official CSVs | Train the original digit-TE GLM, four-leaf LightGBM and GLM-offset model, then compare OOF to the historical run |
| J08 meta-layer refit | Official CSVs and `replay-full.zip` | Refit both disagreement corrections and compare OOF to the historical run |
| Other experiment notebooks | Inputs listed per experiment | Generate the source notebooks and rerun them on the appropriate Kaggle accelerator |

The exact replay starts from frozen upstream and own-model predictions. Retraining every upstream model would require the original authors' code, checkpoint versions and training environment. Some public notebook outputs changed during the competition. The original November P01 and the J08 refit deliberately use different archived Sameer and Dhan versions. [Input hashes and source URLs](../evidence/inputs.json)

## Environment and inputs

Clone the repository and create an isolated Python 3.12 environment. The replay has been exercised on Windows with Python 3.12.13.

```bash
git clone https://github.com/ashml/kaggle-s6e11-credit-card-fraud.git
cd kaggle-s6e11-credit-card-fraud
python -m venv .venv
```

On Windows activate with `.venv\Scripts\Activate.ps1`. On macOS or Linux use `source .venv/bin/activate`. Then install the pinned packages.

```bash
python -m pip install -r requirements.txt
```

Download `train.csv`, `test.csv`, and `sample_submission.csv` from the official data tab with a Kaggle account that has accepted the competition rules. If the Kaggle CLI is configured, these commands download and unpack all three files. [Competition data](https://www.kaggle.com/competitions/playground-series-s6e11/data) · [Rules](https://www.kaggle.com/competitions/playground-series-s6e11/rules)

```bash
kaggle competitions download -c playground-series-s6e11 -p .local/data
python -m zipfile -e .local/data/playground-series-s6e11.zip .local/data
```

## Train J08 from the GitHub release

Save `j08-meta-inputs.npz` to `.local/`. It contains OOF and test arrays for the 15 disagreement features and the ranking offset. These inputs were generated with the archived five-member prediction bank. The release asset omits raw transaction fields, IDs, labels, and fitted J08 coefficients. The command refits both objectives on five folds using the official train labels and applies the low-risk thresholds learned from the corresponding training partitions. [Download J08 inputs](https://github.com/ashml/kaggle-s6e11-credit-card-fraud/releases/download/v1.1.0/j08-meta-inputs.npz) · [Asset checksum](../evidence/j08_public_input.json)

```bash
python scripts/refit.py j08 --data-dir .local/data --j08-features .local/j08-meta-inputs.npz --output runs/j08
```

The expected pooled OOF AUCs are **0.9527536170292557** for Pairwise and **0.9527484420178879** for BCE. `refit_comparison.json` reports the score differences and `submission_verification.json` compares the regenerated CSVs and test rankings with the historical late submissions. The late Pairwise receipt reports **0.94952 private AUC**. The private score can be checked against the receipt and is calculated by Kaggle on labels it holds. [Kaggle receipts](../evidence/kaggle_receipts.json) · [Public training verification](../evidence/j08_public_verified.json)

## Replay P01 from the GitHub release

Save `p01-pre-zone.npz` to `.local/`. The asset contains just the project's blended OOF and test ranks before the risk adjustment. It uses twice the average rank to store every ordering and tie exactly in integer arrays. The program rebuilds the split and risk rules from the Kaggle CSVs and verifies the resulting P01 ranking and OOF AUC. The release includes the blended scores as the starting point. [Download the asset](https://github.com/ashml/kaggle-s6e11-credit-card-fraud/releases/download/v1.0.0/p01-pre-zone.npz) · [Asset checksum](../evidence/public_replay.json)

```bash
python scripts/replay.py --scope p01 --data-dir .local/data --p01-scores .local/p01-pre-zone.npz --output runs/p01
```

Expected pooled out-of-fold ROC AUC is **0.9527568549849198**. The output folder includes `P01_open_stacks.csv`, `p01_oof.parquet`, `p01_metrics.json`, and `replay_report.json`. Kaggle keeps the private labels. The verified test rank hash ties the reproduced prediction to the submission whose receipt reports **0.94948 private AUC**. [Public replay report](../evidence/p01_public_verified.json) · [Kaggle receipts](../evidence/kaggle_receipts.json)

## Replay from the original component predictions

The full source-level replay was checked using locally archived component inputs. These archives include third-party outputs and training artifacts. GitHub serves the J08 meta-features and the P01 blended ranks in their respective releases. Users with the historical working directory can rebuild the two original archives with the commands below. The builder checks each file against the input manifest. An updated notebook output with a different SHA-256 cannot replace a frozen input for an exact replay.

```bash
python scripts/build_snapshot.py --workspace /path/to/s6e11 --output .local/replay-p01.zip --scope p01
python scripts/build_snapshot.py --workspace /path/to/s6e11 --output .local/replay-full.zip
```

`replay-p01.zip` is about 38 MB and contains the six upstream files necessary for P01. `replay-full.zip` is about 769 MB and adds the source predictions for the historical ensemble, ablations, final batch, held-out pairwise correction and J08. Allocate about 3 GB of free disk space for the full input, temporary work files, and outputs. The competition CSVs are acquired separately. The repository tracks hashes and aggregate evidence. ZIP hashes identify the supplied archives. Repacking can change the archive hash, and the runner verifies the hash of each extracted input. [Companion archive checksums](../evidence/snapshot_checksums.json)

## Run and read the audit

```bash
python scripts/replay.py --scope p01 --data-dir .local/data --snapshot .local/replay-p01.zip --output runs/p01
python scripts/replay.py --data-dir .local/data --snapshot .local/replay-full.zip --output runs/full
```

The runner checks every input hash, the F42 fold hash and the reported AUCs. It validates `id,is_fraud`, exact test ID order, finite predictions, and the rank hash for each submission. It writes `replay_report.json` with the regenerated source path and historical and current CSV hashes. The rank hash also covers tie structure and is the verification that matters for ROC AUC across platforms. The output path must be new.

The full route executes the historical `blend.py`, `prepare_submission_batch.py`, and `final_audit_20261130.py` in a fresh temporary directory. The CSVs are regenerated from component inputs. J08 enters this exact path as its archived pair of prediction files. The refit command below rebuilds it from the frozen source columns. The leaderboard data is archived in [Kaggle receipts](../evidence/kaggle_receipts.json). Executing any replay leaves Kaggle submissions untouched.

The recorded Windows replay matched all 39 CSV SHA-256 hashes in addition to the ranking hashes. [Verification report](../evidence/replay_verified.json)

The score figure in the README is generated by `python scripts/plot_scores.py` from `evidence/scores.json` using Matplotlib 3.11.2.

## Retrain our models

```bash
python -m pip install -r requirements-training.txt
python scripts/refit.py trees --data-dir .local/data --output runs/trees --threads 4
python scripts/refit.py j08 --data-dir .local/data --snapshot .local/replay-full.zip --output runs/j08
```

The refits emit `oof.parquet`, `test_scores.parquet`, `metrics.json`, and `refit_comparison.json`. The tree route also outputs fold-wise test predictions and a CSV. Training is checked against the historical AUC with tolerance `2e-5` for the tree route and `2e-6` for J08. Different numerical libraries, CPUs or accelerators can change fitted values. The exact historical submission uses the replay route. On the verification machine, the tree blend took about six minutes and produced `0.950530235` against the historical `0.950527406`. Both J08 OOF AUCs and both test rank hashes matched. [Tree refit evidence](../evidence/trees_refit_verified.json) · [J08 refit evidence](../evidence/j08_refit_verified.json)

The other runs are notebook recipes. Run `python build_notebook.py --help` from the repository root for all variants. The generated `kaggle/<folder>/training.ipynb` and metadata can be used to create a Kaggle notebook. Replace the historical owner in `kernel-metadata.json` with your account before using the Kaggle CLI. `tpu-smoke` and `tpu-full` need the SHA-pinned Storyteller reference at the path specified in `build_tpu.py`. The full local snapshot contains that exact notebook under `research/sources/tpu/`. [Experiment-to-recipe mapping](EXPERIMENTS.md#experiment-map)
