# Experiments and validation

## Data and features

The 24 features cover transaction timing, amount, balance, merchant risk, card and device properties, and behavioral flags. Merchant risk, velocity and CVV retries were the strongest individual numeric signals. Many exact values recurred across train and test. We converted exact values, rounded values and selected digits into smoothed fraud rates and included their support. We also tested cross-column keys and GPT-2 BPE tokens for numeric strings.

The [source fraud dataset](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026) has 20,000 rows and a different distribution. For example, `merchant_risk_score < 13.1` covered three source frauds but none on the full competition train. The original data was used in shift comparisons and selected model experiments, including an independently trained teacher and LM initialization.

## Validation

- **Base layer.** Use `StratifiedKFold(5, shuffle=True, random_state=42)` in competition CSV order. For the supervised encodings in our models, outer-training rows are encoded using inner splits. Validation and test statistics use only the corresponding outer-training partition. Use fixed boosting rounds and average test predictions across folds.
- **Public inputs.** Check exact ID coverage, labels and fold indices whenever provided. Some public NumPy files supply only positional predictions. These use the documented CSV order with source hashes and shape checks. Each member is credited in the [input manifest](../evidence/inputs.json).
- **Comparisons.** Use pooled OOF AUC and per-fold AUC on matching rows. Use a paired DeLong-style interval at fixed predictions. A marginal OOF delta does not account for the uncertainty of trying many recipes, upstream model fitting, or changing the split. Using a bank of shared base OOF for cross-fitted meta-models also falls short of fully nested base-layer refitting.
- **Ranking.** With average ranks for ties, transform each model via `logit((rank − 0.5) / n)` on OOF and test separately. For P01 use weights `0.50 / 0.25 / 0.25` for Davut / Dhan Wide Mix / Sameer Nested Winner. Subtract more than the range of the blended score from each flagged row, preserving the score order within the flagged and unflagged groups.
- **Z1 and Z3.** Z1 means merchant risk below the minimum positive risk on the fitted partition. Z3 requires zero CVV retries and prior disputes, zero in six behavioral flags, and `velocity_score <= 4.1`. Among rows that meet those conditions, it uses the minimum positive merchant risk to define the lower region. The final union is refitted on full train for test. Z3's predicates come from published EDA of the same training dataset, which limits the independence of its validation. [Risk rules in code](../stack_experiments.py) · [Public EDA](https://www.kaggle.com/code/mathsonchain/s6e11-fraud-what-worked-what-didn-t)

## Learned ranking with J08

J08 takes the disagreements of five predictions with a fixed anchor. The anchor uses 50% Davut, 25% Dhan Wide Mix, and 25% Sameer. J08 also observes the Wide + LM stack and my J03 GLM with four-leaf boosting, shared numeric-token target encoding, conditional ranks, and splines. The Dhan and Sameer artifacts used for J08 are later versions than the files used for P01. Their SHA-256 hashes are recorded with the results. [J03 metrics](../evidence/campaign/cpu_joint_structured.json) · [J08 inputs](../evidence/campaign/cpu_final_meta.json)

I multiply each of the five disagreements by three smooth functions of the anchor percentile. This gives the model 15 features and lets it treat disagreements differently near the low, middle, and high ends of the ranking. Within each fold's training partition, it samples non-fraud partners near each fraud at three rank-window widths. The pairwise variant minimizes a regularized logistic loss on fraud/non-fraud score differences. A BCE variant uses the same features and ranking offset. For validation and test, I clip each correction to ±0.12, scale it by 0.25, and apply Z1/Z3 after adding it to the anchor. [Training code](../cpu_final_meta.py)

| Candidate | OOF AUC | Private AUC | Evaluation |
|---|---:|---:|---|
| J08 anchor | 0.952745428 | — | Matched OOF control |
| J08 BCE | 0.952748442 | 0.94950 | Late Kaggle score |
| **J08 Pairwise** | **0.952753617** | **0.94952** | Late Kaggle score |
| P01 | 0.952756855 | 0.94948 | Official scoring submission |

The pairwise variant improved on its anchor by `0.00000819` OOF, with 3/5 fold wins and a paired 95% interval of `[−0.00000383, +0.00002021]`. Its direct comparison against P01 was also within CV noise. The late private result provides a second measurement at Kaggle's reported precision. The contribution of J03 to J08 was not measured in a standalone matched ablation. [J08 audit](../evidence/campaign/cpu_final_meta.json) · [Direct comparison with P01](../evidence/diagnostic_oof.json)

Two late files contained only models I trained. The tree and MLP blend scored `0.950493266` OOF and `0.94756` private. The GLM and LightGBM blend scored `0.950527406` OOF and `0.94745` private. These provide a direct benchmark for the gain available from combining predictions with the wider OOF bank. [Kaggle scores](../evidence/scores.json)

## Why P01 was a useful fallback

| Step | Result | Decision |
|---|---:|---|
| Wide + LM reference | 0.952565134 OOF | Trustworthy anchor with a public OOF pair |
| Equal blend with Davut | 0.952669 OOF | Positive paired delta over Wide + LM |
| Add Z1 (B00) | 0.952701795 OOF | Retained as validation anchor |
| Four equally weighted stacks (B01) | 0.952729551 OOF | Promising, interval vs B00 included zero |
| Three stacks at 50/25/25, Z1/Z3 (P01) | 0.952756855 OOF | Won against B00 in 5/5 folds and 5/5 ID blocks |
| Pairwise update (P03) | +0.00002105 on the published holdout | Test-only diagnostic, with a limited held-out check and no full paired OOF |
| Ladder mix (P02) | 0.95393 public | Public comparator with no matched full OOF |

The final-day ablations reproduced P01 before applying any new corrections. P01 + 10% Xiffly attained a slightly higher point estimate (`0.952771570`) with 3/5 fold wins and an interval crossing zero. P01 + 10% Rishabh attained `0.952767017` using a base F42 bank with a different meta-layer seed. Both were scored after the deadline. The hard extension to low-risk cells dropped OOF AUC to `0.950333518`. In fold-local checks, the added cells contained 49 frauds among 44,626 rows. [Final audit](../evidence/final_audit.json) · [Full diagnostic OOF audit](../evidence/diagnostic_oof.json)

Kaggle's selected finals were P01 and B00. P01 had the better OOF and private AUC of the two, while B00 was the simpler Z1-only control. J08 is the primary model in this case study because it exposes and retrains the learned correction. P01 is its fixed-weight fallback and remains the official scoring submission. [Final selection](../evidence/final_selection.json)

## Experiment map

| Run | Hypothesis | Result or decision | Recipe and evidence |
|---|---|---|---|
| Own trees | Digit and exact-value TE plus a shallow boosted correction | GLM `0.949997`, GLM-offset `0.950485`, fixed blend `0.950527` | `build_notebook.py trees` · [metrics](../evidence/campaign/own_trees.json) |
| Own MLP | Residual MLP adds complementary ranking | `0.949533` standalone, no gain in the tested blend | `build_notebook.py neural` · [metrics](../evidence/campaign/own_neural.json) |
| C02 / C04 | BPE target encodings and train-size-adjusted support | Compared the raw margins, rank alignment and holdout behavior at fixed mix weights | `glm-v2` / `glm-rate` · [C02](../evidence/campaign/cpu_glm_v2.json) · [C04](../evidence/campaign/cpu_glm_rate.json) |
| C03 | Hierarchical fraud/non-fraud density with learned conditional terms | Measured standalone and as a marginal ensemble addition | `density` · [metrics](../evidence/campaign/cpu_density.json) · [blend](../evidence/campaign/c03_blend.json) |
| Local CPU features | Neighbor rates, pair residuals, conditional ranks, splines | All four lift the GLM-offset to `0.950826` from `0.950541`, with no clear ensemble lift | [`cpu_features.py`](../cpu_features.py) · [metrics](../evidence/campaign/cpu_features.json) |
| L02 | Compact target-first GPT-2 on TPU, with multiple field orders | `0.949766` standalone, about `+0.000003` over B00 with 10% normalized weight and an interval crossing zero | `tpu-smoke` / `tpu-full` · [metrics](../evidence/campaign/tpu_full.json) |
| M01 | Regularized fit on family-level prediction features | Fixed B00 remained the control | `meta` · [metrics](../evidence/campaign/cpu_meta.json) |
| J02 | Sparse categorical indicators improve BPE-TE | Indicators hurt the matched controls even after convergence | `joint-sparse` · [metrics](../evidence/campaign/cpu_joint_sparse_v2.json) |
| J03 | Shared token rates, conditional ranks and splines | `0.951095` raw standalone, `0.951121` after test-CDF normalization, negligible lift at 10% | `joint-structured` · [metrics](../evidence/campaign/cpu_joint_structured.json) |
| J04 | Asymmetric smoothing windows and linear-leaf boosting | Compare both additions on matched GLM-offset controls | `transfer-windows` · [metrics](../evidence/campaign/cpu_transfer_windows.json) |
| J05 | Pairwise loss, BCE and hybrid loss for the same residual MLP | Compare the three losses plus the matched GLM | `transfer-pairwise` · [metrics](../evidence/campaign/cpu_transfer_pairwise.json) |
| J06 | Source-only CatBoost as a teacher feature | Compare with an otherwise matched model and test a 10% stack addition | `transfer-teacher` · [metrics](../evidence/campaign/cpu_transfer_teacher.json) |
| J07 | Keep the GLM and add field-level attention | `0.950819` normalized standalone, no reliable improvement at 5% or 10% in P01 | `transfer-attention` · [metrics](../evidence/campaign/cpu_transfer_attention.json) |
| J08 | Learn a risk-dependent correction from model disagreement | Pairwise `0.952754` OOF, `0.94952` private as a late submission | `final-meta` · [metrics](../evidence/campaign/cpu_final_meta.json) |

Recipe names are arguments to `python build_notebook.py`. See the [chronological Russian log](EXPERIMENT_LOG.ru.md) for decision thresholds, previous-season transfers, and failed or inconclusive variations. The [public feature index](../evidence/public_feature_index.json) records feature references in 87 inspected notebooks. The [campaign records](../evidence/campaign/) include additional normalized, calibration and blend runs.

## Private leaderboard audit

P01 and P03 tied at `0.94948` at Kaggle's displayed precision. P02's `0.95393` public ranked first among the team's timely files, while its `0.94894` private ranked last. The 50/50 P01/P02 blend also fell below P01 (`0.94930` private). The two best late candidates were J08 pairwise and P01 + Rishabh, both at `0.94952`. P01 + Xiffly and J08 BCE followed at `0.94951` and `0.94950`. There are no private labels for a paired confidence interval. [All 39 scores](../evidence/scores.json)

![Public and private AUC for all 39 submissions](../figures/leaderboard_transfer.png)

The second-place write-up offers a useful comparison. D1 reported `0.953299` CV and scored `0.95003` private. Its bank held individual OOF model predictions and its meta-layer combined a group-penalized regularized model with a smaller forward-selected model. Our central P01 worked with three already aggregated stacks. The difference in available model-level signals is a plausible contributor to the gap. The published ablations do not identify its exact share. [Second-place solution](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution)
