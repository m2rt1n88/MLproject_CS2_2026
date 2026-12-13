# Pre-Match Win-Probability Estimation for Professional Counter-Strike 2

| Project information | Detail |
|---|---|
| Institution | Beijing Normal-Hong Kong Baptist University (BNBU) |
| Course | DS 4023 Machine Learning (1002), Autumn 2026 |
| Group | Group 18 |
| Members | Zirui WANG (2430026212), Pengran WANG (2130013034), Yucheng ZENG (2430026263), Xuancheng ZHANG (2430026280) |
| Date | December 2026 |

This project estimates the probability that the first-named team wins a professional Counter-Strike 2
match, using only information available before the match starts. It covers data cleaning, pre-match
feature construction, tabular and sequence model training, probability fusion, confidence-gated
selective prediction, an offline dashboard and automated tests. The whole pipeline is reproducible on
CPU.

## Contents

- [1. Data](#1-data)
- [2. Method and models](#2-method-and-models)
- [3. Test-set results](#3-test-set-results)
- [4. Setup](#4-setup)
- [5. Usage](#5-usage)
- [6. Repository layout](#6-repository-layout)
- [7. Data source and scope](#7-data-source-and-scope)
- [8. Second dataset (map-level, known-map)](#8-second-dataset-map-level-known-map)

## 1. Data

The primary data come from the Kaggle *Counter-Strike Pro Matches* dataset; the underlying match
records were scraped from HLTV. All series-level experiments (sections 1–3) use the cleaned `clean_v2`
snapshot: 11,387 professional matches, split chronologically into three disjoint parts. A separate
map-level dataset is documented in section 8.

| Split | Matches | Period |
|---|---:|---|
| Train | 7,260 | up to 2025-09-30 |
| Validation | 1,968 | 2025-10-01 to 2026-03-31 |
| Test | 2,159 | 2026-04-01 to 2026-10-31 |

Within the training period we additionally keep 6,185 out-of-fold (OOF) predictions, used for
hyperparameter selection, calibration and threshold choice. Validation and test data are never used
for fitting. Provenance and cleaning notes are recorded in `data/processed/clean_v2/manifest.json`;
the cleaning code lives in `data/cleaning/`.

## 2. Method and models

### 2.1 Pre-match features

All features are available before the match begins: Elo ratings, recent form, head-to-head history,
rosters and player history, map-pool performance, schedule-adjusted graph strength, rest intervals and
similar signals, 41 dimensions in total. Sequence models additionally consume each team's sequence of
earlier match days and never use the current day or later.

### 2.2 Models

- **Tabular models**: enhanced logistic regression, KNN, random forest (41 features), LightGBM
  (enhanced features) and MLP form the five default models. Twelve further comparison / ablation
  models (logistic regression, linear SVM, AdaBoost, naive Bayes, decision tree, Bradley–Terry, Elo
  baselines, ...) are kept for benchmarking only and are exposed through no default prediction entry.
- **Sequence model**: a Siamese LSTM over both teams' historical match sequences, combined with the
  pre-match features used by enhanced logistic regression.
- **Fusion**: member probabilities are averaged first, and the output gate is applied afterwards.
  Enhanced logistic regression and the Siamese LSTM weight 50% each; the four-model blend weights the
  LSTM, MLP, enhanced logistic regression and random forest 25% each.
- **Confidence gate**: every prediction entry except the dashboard uses a 60% gate. When
  `max(p, 1-p) >= 0.60` the predicted winner is emitted; otherwise the probability is kept, the winner
  is left empty and the row is marked `abstain`. No training sample is discarded.

The full set of 21 configurations, per-match probabilities and metrics is indexed in
[models/index.csv](models/index.csv); details on the result files are in [reports/README.md](reports/README.md).

## 3. Test-set results

Higher accuracy and lower log loss are better. Coverage is the share of matches that pass the 60%
gate and therefore receive an explicit winner.

| Model | Full accuracy | Full log loss | Coverage |
|---|---:|---:|---:|
| Enhanced logistic regression | 62.76% | 0.63324 | 51.23% |
| KNN | 63.27% | 0.63819 | 53.45% |
| Random forest (41 features) | 62.95% | 0.63929 | 49.61% |
| LightGBM (enhanced features) | 62.76% | 0.63859 | 53.22% |
| MLP | 62.85% | 0.63502 | 46.32% |
| Siamese LSTM (CPU retrain) | 62.20% | 0.63287 | 53.22% |
| Enhanced logistic regression + LSTM (50% each) | 62.67% | 0.63173 | 51.60% |
| LSTM + MLP + enhanced logistic regression + random forest (25% each) | 62.81% | 0.63334 | 49.05% |

Full-field accuracy is clustered between 62% and 63%; the lowest log loss is achieved by the enhanced
logistic regression + LSTM blend (0.63173). This test window had already been inspected during model
development, so the numbers above are a reproduction and exploratory comparison on existing data, not
an independent blind test, and they do not guarantee future accuracy.

## 4. Setup

Reference environment: **Windows x64, Python 3.12.14, scikit-learn 1.10.0, CPU-only PyTorch 2.9.1**.
No GPU is required. Dependencies are managed solely by the root `requirements.txt`. From the project
root:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\Activate.ps1
```

All commands below assume the project root and an activated virtual environment.

## 5. Usage

### 5.1 Offline dashboard

Open [dashboard/index.html](dashboard/index.html) directly in a browser; no server is needed. The
dashboard shows raw predicted probabilities and does **not** apply the 60% gate. The fixture list lives
in `dashboard/event.json`; after editing it, regenerate the displayed data:

```powershell
python -B -m scripts.apps.build_singapore_dashboard
```

### 5.2 Verification and prediction

```powershell
# Verify frozen weights, data dependencies and published results
python -B -m scripts.training.train_release_models verify

# Predict one match with the frozen enhanced logistic regression
python -B -m scripts.apps.predict_matchup "Team Falcons" "TYLOO" --model logistic_regression_enhanced

# Predict one match with each of the five default models (not a fusion)
python -B -m scripts.apps.predict_matchup "Team Falcons" "TYLOO" --model all

# Batch prediction: input CSV in clean_v2 feature format, labels not required
python -B -m scripts.apps.predict_confidence --input features.csv --model all --out predictions.csv
```

### 5.3 Training and evaluation

```powershell
# Rebuild the five default models and evaluate the 60% gate
python -B -m scripts.evaluation.evaluate_confidence

# Full comparison across the 18 model variants
python -B -m scripts.evaluation.evaluate_confidence --all-variants

# Retrain the LSTM with the locked configuration; evaluate its gate and the LR + LSTM blend
python -B -m scripts.evaluation.evaluate_lstm_confidence --out reports/lstm_confidence_repro

# Evaluate the equal-weight four-model blend from existing per-match results
python -B -m scripts.evaluation.evaluate_four_model_fusion --out reports/four_model_fusion_repro
```

The last two commands require an empty output directory; reproduce into a `*_repro` name instead of
overwriting published results. The four-model blend reads
`reports/confidence_primary/predictions.csv` and `reports/lstm_confidence/predictions.csv`, so pointing
the LSTM run at a new directory does not change its inputs. Retrained LSTM weights are written to
`models/lstm/runs/<output-dir>/model.pt`.

### 5.4 Tests

```powershell
python -B -m unittest discover -s tests
```

The suite covers temporal isolation, feature alignment, probability complementarity, gate boundaries,
sequence and fusion logic, model-directory consistency, and the dashboard's handling of low-probability
outcomes.

## 6. Repository layout

```text
MLproject/
├── README.md                 Project documentation and entry points
├── requirements.txt          Single dependency manifest
├── scripts/                  Feature, training, evaluation, prediction and plotting code
│   ├── core/                 Splits, metrics and confidence-gate utilities
│   ├── features/             Pre-match and sequence feature builders
│   ├── training/             Model training scripts and the model registry
│   ├── evaluation/           Gate evaluation, calibration, fusion and metric summaries
│   ├── apps/                 Command-line prediction and dashboard generation
│   ├── reporting/            Figures and model-catalog export
│   ├── model_families/       Legacy model implementations and tuning code
│   └── experiments/          One-off experiment scripts
├── tests/                    Automated tests
├── data/                     Raw and processed data, cleaning code and fingerprints
├── models/                   Weights, metrics, metadata and fusion recipes (baselines in baselines/)
├── reports/                  Metrics, per-match probabilities, figures and experiment records
├── dashboard/                Offline page, fixture configuration and team logos
└── output/pdf/               Exported course report
```

Models live in `models/<model-name>/`, comparison / ablation models in `models/baselines/<model-name>/`;
the authoritative path of each model is the `directory` column of `models/index.csv`. The 18 tabular
models ship `model.joblib`, the retrained Siamese LSTM ships `models/lstm/model.pt`. Each directory
contains `metrics.csv` (validation and test metrics) and `metadata.json` (data provenance); fusion
models add `recipe.json` listing the member models and weights. The catalog can be regenerated with
`python -B -m scripts.reporting.export_model_catalog`.

## 7. Data source and scope

- Source: Kaggle *Counter-Strike Pro Matches* (records originally scraped from HLTV), used for
  coursework and experimental analysis.
- Predicted probabilities are statistical estimates from pre-match information. They are not a
  guarantee of match outcomes and must not be read as betting advice.
- Legacy model implementations now live in `scripts/model_families/`, with their tuning and prediction
  records under `reports/model_experiments/`. The written report (`Report_Group18.docx` /
  `Report_Group18.pdf`) and the course specification (`ML2026project.docx`) stay in the working directory
  but are not tracked in the repository.
- Local virtual environments, third-party downloads and machine-local backups are not part of the
  delivery.

## 8. Second dataset (map-level, known-map)

Sections 1–3 report only the first dataset (series-level: one row per BO3, 11,387 matches). The project also
uses a second dataset whose unit of prediction is a **single played map**: the winner of that map
(`team1_win`) given that the map is already known after the veto. Label units, date ranges and model
families differ, so the map-level ~73% must not be subtracted from the series-level ~62% and read as a gain.

### 8.1 Contents

| Data | Location | Scale | Period | Notes |
|---|---|---|---|---|
| Kaggle v2 (frozen) | `data/raw/victorpicinin-cs2-v2.zip` → `known_map_v2/data/maps.csv` | 1,202 raw rows → 1,175 non-placeholder maps → **1,010 complete maps / 577 series**, 148 columns | 2023-11-12 to 2024-01-20 | Cleaned with the upstream Archotium recipe at commit `9199a3c`; 71 statistics per side plus the map name; licensed Apache 2.0 |
| Extended segment | `known_map_v2_extended/data/maps.csv` | +11,605 maps → **12,615 maps / 6,150 series** total, 148 columns | 2023-11-12 to 2026-10-31 | First 1,010 rows copied byte-for-byte, then accepted `clean_v3` maps from 2024-01-21 on; column names and order unchanged |
| Five-metric trial | `known_map_v2_extended/data/five_metrics_v1/maps.csv` | 158 columns | same | Five Rating 3.0 aggregates added per side; 92 shared columns are populated on 7,375/11,605 appended maps, another 50 stay empty in the appended segment |
| HLTV Rating 3.0 per player per map | `data/processed/hltv_rating_v1/rating.csv` | 3,543 scoreboard pages / 35,430 rows (10 players per page) | development-period target maps | Version 3.0 throughout, mean 1.08, range 0.12–3.57; warmup/inner-train/early-stop/val coverage 100%, only 19.2% of pages after the training cutoff |
| Reference data | `data/reference/` | Monthly Valve global standings snapshots (commit and sha256 recorded), point516 feature table | from 2024-08 | Reference only; never used in training |

Row identity: a positive `matchID` belongs to the Kaggle/HLTV namespace, a negative one is the local
`clean_v3` ID negated; rows join on `(matchID, map)`. `row_provenance.csv` records each map's source, 90-day
window start, proxy lineup dates and history coverage counts. IDs and source labels must never be used as
model features.

### 8.2 Temporal protocol and leakage audit

- The target map is treated as known (after the veto); series outcomes are not predicted and no veto is
  simulated.
- History is restricted to the same map in **[target day − 90 days, target day)**. All inputs for a day are
  queried before that day's results are written, so a later map of the same series never sees an earlier one.
- Lineups use each team's **most recent complete five-player roster** as a proxy, never the target match
  roster (roster completeness correlates with winning); missing history, missing metrics or an incomplete
  roster stays empty instead of being filled with 0.
- 111 Kaggle maps were aligned on date, map, teams and winner; at least one side of 2 maps contains post-match
  statistics of the target map, and `2024-01-19 Eternal Fire vs MOUZ (Inferno)` was confirmed independently
  with per-map HLTV data. The 70%+ reported on the original prefix therefore describes this fixed dataset
  only, is not pre-match accuracy, and is not comparable with section 3.
- Rating 2.0 / 2.1 / 3.0 are not interchangeable; 3.0 is re-derived locally by round weighting and is not
  necessarily the rating published at the time. Headshot rate, utility damage and the two rescue statistics
  are largely empty in the appended segment (the headshot pipeline eventually filled one side of one target
  map).

### 8.3 Models and results

The map-level models are separate from the main pipeline. Their ranking has 21 rows (20 models/variants plus
a majority-class baseline), evaluated with 30 series-grouped random splits and one date holdout (790 maps up
to 2024-01-15 for training, 220 maps from 2024-01-16 to 01-20 for testing):

| Model | Grouped mean accuracy | Date-holdout accuracy | Date-holdout log loss |
|---|---:|---:|---:|
| LightGBM | 73.55% | 74.55% | 0.4844 |
| XGBoost | 73.44% | 75.00% | 0.4887 |
| M3 stacking | 73.42% | 72.73% | 0.4882 |
| M1 random forest | 72.93% | 75.00% | 0.4988 |
| Two-feature logistic regression | 72.25% | 72.73% | 0.5139 |
| Decision tree | 71.52% | 75.45% | 0.5167 |
| M2 logistic regression | 70.65% | 73.18% | 0.5083 |
| Majority-class baseline | 53.28% | 55.45% | 0.6879 |

The date holdout covers only 220 maps over 5 days, so a one-map difference (0.45pp) is not a real gap, and
LightGBM leads XGBoost by just 0.11pp across grouped splits. Keeping the frozen M2 classifier and changing
only the input, a two-feature "same-map rating difference" model already reaches 71.90% grouped mean
accuracy.

The map-level LSTM (`known_map_recent/lstm/`, trained only on data before 2026-04-01, 1,596 validation maps)
reaches log loss 0.6588 / accuracy 59.84% in its `base` configuration, against 0.6603 / 59.52% for a static
logistic regression and 0.6869 / 56.39% for the constant baseline; `headshots_only` gives 0.6665 and
`rating3_headshots` gives 0.6702, both worse than `base` (single seed, not statistically significant).
Headshot features cover 25.7% of maps on any side and 1.8% on both sides; Rating 3.0 covers 97.9% and 83.4%.
Weights are in `models/lstm_release/`, reports in `reports/known_map_lstm_release/`.

### 8.4 Location, reproduction and limits

- Code: `known_map_v2/` (baseline models and ranking), `known_map_v2_extended/` (extension build and
  backfill), `known_map_recent/` (HLTV backfill and the map-level LSTM), `scripts/train_known_map_lstm.py`.
- These directories exist only on the local branch `v2-dataset-expansion` (tracking
  `origin/v2-dataset-expansion`), not on main. The branch forked from the frozen M2 release and keeps the
  older layout (flat `scripts/`, models named M1/M2/M3/M4, plus `clean_v3` and `hltv_rating_v1`); it is not
  compatible with main's `scripts/*` packages, default five models or 60% gate evaluation.
- On that branch the series-level M1/M2 report development-validation numbers only (M1 random forest, 31
  features: 61.59% / 0.644188; M2 enhanced logistic regression, 41 features: 63.26% / 0.633779) and were
  never evaluated on the test window; test-set results are published on main only.
- Reproduction (from the branch root):

```powershell
# Retrain the 20 map-level models and the baseline, skipping TabPFN
python -B -m known_map_v2 train --skip-tabpfn

# Verify the weights and reports shipped with the delivery
python -B -m known_map_v2 verify

# Rebuild the extended snapshot (the output directory must not exist)
python -B -m known_map_v2_extended.build --out known_map_v2_extended/runs/rebuild

# Retrain the map-level LSTM; predict one map (use a date after the training cutoff for a true out-of-sample forecast)
python -B -m scripts.train_known_map_lstm --out-root temp/lstm_reproduce --report-dir temp/lstm_reports
python -B -m known_map_recent.lstm.predict --team1 "team vitality" --team2 "team spirit" --map mirage --day 2027-01-15
```

- Licensing: Kaggle v2 is Apache 2.0; the Ektarr *Counter-Strike Pro Matches* data are CC BY-SA 4.0;
  `csgopred` source is MIT; headshot patches come from public OpenCS2 replay data. Third-party projects under
  `references/` are for reading only and are excluded via `.gitignore`.
- Limits: HLTV per-map statistics pages return 403, so the backfill stopped at a small sample (12 matches /
  30 maps / 300 per-map player records); the TabPFN pretrained base is not distributed with the repository;
  most backfill flows depend on raw HTML and scraping stores that are not delivered, so they cannot be
  resumed as-is.



