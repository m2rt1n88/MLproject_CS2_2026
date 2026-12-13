# reports/

Generated numeric outputs: metric tables, per-match probabilities, run metadata, figures.
Method notes live in the root [README.md](../README.md). Every number quoted in a report should trace
back to a `summary.csv` or `metrics.json` in this tree.

Directories are grouped by evidence level, not by date. Splits are fixed at v9-clean-v2: 7,260 train,
1,968 validation, 2,159 test, 6,185 training-period OOF rows. Higher accuracy and lower log loss are
better; `selected_*` columns cover only matches kept by the 60% gate and do not replace `full_*`.

## 1. Primary results

Source of the test-results table in the root README.

| directory | contents | command |
|---|---|---|
| `release/` | frozen baselines: random forest (31 features), enhanced logistic regression; project-wide baseline source | `python -B -m scripts.training.train_release_models`, `python -B -m scripts.features.build_test_features` |
| `confidence_primary/` | 60% gate for the five default models | `python -B -m scripts.evaluation.evaluate_confidence` |
| `lstm_confidence/` | Siamese LSTM plus 50/50 fusion with enhanced logistic regression | `python -B -m scripts.evaluation.evaluate_lstm_confidence --out reports/lstm_confidence` |
| `four_model_fusion/` | equal 25% fusion of LSTM, MLP, enhanced logistic regression, 41-feature random forest | `python -B -m scripts.evaluation.evaluate_four_model_fusion --out reports/four_model_fusion` |

## 2. Supporting experiments

Justify the feature set, model choice and probability quality.

| directory | contents | command |
|---|---|---|
| `ablation/` | group-wise removal of the 41 features, with significance columns | `python -B -m scripts.features.ablation` |
| `calibration/` | calibration metrics and reliability summary | `python -B -m scripts.evaluation.calibration_report` |
| `ceiling_audit/` | identifiability audit of the Bayes ceiling | `python -B -m scripts.evaluation.audit_bayes_ceiling` |
| `neural_models/` | MLP, Siamese LSTM, stacking: OOF/val/test outputs, metrics, test manifests | `python -B -m scripts.training.train_mlp`, `...train_siamese_lstm`, `...stack_models`, `...score_neural_models_test` |
| `basic_models/` | decision tree, naive Bayes, 41-column random forest comparison | `python -B -m scripts.training.train_basic_models` |
| `four_models/` | early four-model comparison and KNN sweep (`knn_sweep.csv`) | `python -B -m scripts.evaluation.four_models` |
| `primary_models/` | aggregated five-model table; `provenance.json` points at `confidence_primary/` | `python -B -m scripts.evaluation.report_primary_models` |
| `figures/` | figures for reports and slides | `python -B -m scripts.reporting.make_figures` |

## 3. Historical and exploratory runs

Kept for the record, **not** part of the final scheme. Some use different metric definitions and will
not match the root README.

| directory | contents | command |
|---|---|---|
| `confidence/` | gate evaluation for all 18 variants; `archived_validation.csv`, `qa.json` | `python -B -m scripts.evaluation.evaluate_confidence --all-variants` |
| `confidence_cascade/` | two-stage cascade gate | `python -B -m scripts.experiments.evaluate_confidence_cascade` |
| `confidence_training/` | gate fixed on the training period only | `python -B -m scripts.experiments.evaluate_confidence_training` |
| `map_confidence_patch/` | map-level confidence patch | `python -B -m scripts.experiments.evaluate_map_confidence_patch` |
| `published_roster_proxy/` | published roster proxies; needs `data/reference/valve_global_monthly/`, removed from the delivery | `python -B -m scripts.experiments.evaluate_published_roster` |
| `model_experiments/` | parameter searches and stacking screens (`stacking`, `stacking_broad`, `logistic_regression_enhanced_*`) | `scripts.model_families.*` |
| `predictions/` | per-match probabilities of early baselines, e.g. `val/elo.csv` | `python -B -m scripts.experiments.evaluate_elo_baseline` |

`elo_validation.json` (directory root): Elo K sweep on validation, `k = 32`; read by the sequence
feature builder.

## 4. File naming

| file | meaning |
|---|---|
| `summary.csv` | metrics per model and split (accuracy, log loss, Brier, coverage, intervals) |
| `metrics.csv` / `metrics.json` | same, for ungated model comparisons |
| `predictions.csv` / `*_{oof,val,test}.csv` | one row per match: `p_team1` and label |
| `run.json` | base commit, threshold, split sizes, versions, sha256 of every input |
| `locked_settings.json` | hyperparameters locked for that run |
| `test_manifest.json` | test date range, sample size, sha256 of weights and recipe |
| `selection.json` | chosen configuration and candidate scores |
| `provenance.json` | which directory/file produced this result |

## 5. Rules

1. Do not hand-edit CSV/JSON here — they are generated and manual edits break the sha256 checks in `run.json`.
2. Rerun into a new `--out` directory (use a `*_repro` suffix); do not overwrite existing results.
3. Do not delete files that code and tests depend on:
   - `confidence/{summary,predictions}.csv` — 13 of the 21 directories under `models/` reference it; `tests/test_model_layout.py` checks its sha256.
   - `confidence_primary/summary.csv`, `lstm_confidence/summary.csv`, `four_model_fusion/summary.csv` — same check.
   - `release/*`, `neural_models/mlp_{oof,val}.csv` — baseline inputs of `scripts.evaluation.evaluate_confidence`.
   - `basic_models/metrics.csv`, `four_models/knn_sweep.csv`, `neural_models/mlp_metrics.json`, `model_experiments/logistic_regression_enhanced_clean_v2/families/selection.json` — read by `scripts.training.model_registry.locked_settings()`.
   - `predictions/val/elo.csv` — asserted by `tests/test_training_protocol.py`.
4. Adding a directory? Add one row to section 2 or 3.

## 6. Size

About 43 MB total; `model_experiments/` (13 MB), `confidence/` (7.5 MB) and `ablation/` (6 MB)
dominate, mostly per-match probabilities. Deleting those probabilities is safe as long as the files
listed in section 5 stay, otherwise `python -m unittest discover -s tests` fails.
