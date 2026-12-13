# Map-Level CS2 Dataset Expansion and HLTV Rating 3.0

| Project information | Detail |
|---|---|
| Institution | Beijing Normal-Hong Kong Baptist University (BNBU) |
| Course | DS 4023 Machine Learning (1002), Autumn 2026 |
| Group | Group 18 |
| Members | Zirui WANG (2430026212), Pengran WANG (2130013034), Yucheng ZENG (2430026263), Xuancheng ZHANG (2430026280) |
| Date | December 2026 |

This branch (`v2-dataset-expansion`) delivers the second dataset of the project: a map-level extension of the
frozen Kaggle Counter-Strike 2 snapshot, the pre-match map features rebuilt around it, and an independently
captured HLTV Rating 3.0 table. The unit of prediction is a **single played map** whose identity is already
known after the veto. The series-level models, probability fusion, dashboard and test-set results are
maintained on `main` and are not repeated here.

The branch ships data, the capture and packaging scripts that produced it, and the verification records; it
does not ship trained models, raw HTML, or the first-dataset snapshots that the series-level scripts consume.

## Contents

- [1. Datasets](#1-datasets)
- [2. Schema, row identity and coverage](#2-schema-row-identity-and-coverage)
- [3. Temporal protocol and leakage audit](#3-temporal-protocol-and-leakage-audit)
- [4. Scripts](#4-scripts)
- [5. Repository layout](#5-repository-layout)
- [6. Environment and verification](#6-environment-and-verification)
- [7. Sources, licensing and limits](#7-sources-licensing-and-limits)
- [8. Relation to main](#8-relation-to-main)

## 1. Datasets

Every published table lives under `data/`. Each directory carries a `manifest.json` with row and column
counts, date range, coverage, policy notes and the SHA-256 of each delivered file.

| Dataset | Location | Scale | Period | Notes |
|---|---|---|---|---|
| Frozen Kaggle v2 (input baseline) | `data/kaggle_v2/maps.csv` | 1,202 raw rows → 1,175 played maps → **1,010 complete maps / 577 series**, 148 columns | 2023-11-12 to 2024-01-20 | Cleaned with the upstream Archotium recipe at commit `9199a3c`; 71 statistics per side plus the map name; Apache 2.0 |
| Extended map-level table (recommended) | `data/map_v2_main/` | **12,615 maps / 6,150 series**, 158 columns | 2023-11-12 to 2026-10-31 | First 1,010 rows copied byte-for-byte, then 11,605 accepted `clean_v3` maps from 2024-01-21 on; adds verified Rating 3.0 and headshot history |
| Five-metric Rating 3.0 trial | `data/map_v2_five_metrics/` | 12,615 maps / 6,150 series, 158 columns | same | Same schema driven by a much smaller metric history (195 rating rows); superseded by `map_v2_main`, kept as the trial record |
| HLTV Rating 3.0 per player per map | `data/hltv_rating_v1/rating.csv` | 3,543 scoreboard pages / 35,430 rows (10 players per page), 6 columns | development-period target maps | Version 3.0 throughout, no missing values, mean 1.0813, range 0.12–3.57 |
| Ranked backfill plan | `data/backfill_plan_ranked.json` | 8.1 MB candidate list | — | Local plan only; generated without any site request |

`data/map_v2_main/` holds the table plus the material needed to audit it:

| File | Content |
|---|---|
| `maps.csv` | The 12,615-map table, 158 columns |
| `manifest.json` | Counts, date range, coverage blocks and SHA-256 of every file |
| `row_provenance.csv` | Per-map source, 90-day window start, proxy lineup dates and history coverage counts |
| `metric_history.json` | Merged player-map metric history: 37,422 Rating 3.0 rows and 258 headshot rows |
| `headshot_history.json` | 106-row OpenCS2 headshot history kept as its own lane |
| `hltv_history_patch.json` | 14 validated past-only HLTV history rows |
| `evidence/` | Structured capture records (source URLs, page SHA-256, capture and import timestamps) plus the import reports |

`data/kaggle_v2/` keeps the frozen prefix as a standalone deliverable, so the upstream snapshot can be reused
without the extension.

## 2. Schema, row identity and coverage

- **Columns.** 158 columns = the 148 Kaggle columns (including ten `Headshot_%` aggregates, five per side)
  plus ten `Rating_3.0` aggregates (`T1`/`T2` × `max`, `mean`, `min`, `std`, `sum`).
- **Rows.** A positive `matchID` belongs to the Kaggle/HLTV namespace; a negative one is the local
  `clean_v3` ID negated. Rows join on `(matchID, map)`. IDs and source labels must never be used as model
  features.
- **Rating 3.0 coverage (appended segment).** Complete on at least one side of 1,253 maps and on both sides
  of 45 maps out of 11,605; 7,287 maps have at least one observation for all five players of a side.
- **Headshot coverage (appended segment).** Complete on at least one side of 36 maps and on both sides of
  none; the values come from 29 mapstats pages. Headshot rate, utility damage and both save statistics are
  largely empty in the appended segment, and empty cells are never filled with 0.
- **Rating 3.0 table.** 4,291 pages were planned and 3,543 captured (19 further pages sit outside the plan),
  giving 35,430 rows with no missing rating. Coverage is complete for the warmup, inner-train, early-stop and
  validation slices, but only 19.2% (182 of 949 pages) after the development cutoff, so the table must not be
  read as full historical coverage.

## 3. Temporal protocol and leakage audit

- The target map is treated as known after the veto; only the winner of that map is predicted. Series
  outcomes are not predicted and no veto is simulated.
- History is restricted to the same map in **[target day − 90 days, target day)**. All features of a UTC day
  are emitted before that day's results are ingested, so a later map of a series never sees an earlier map of
  the same series.
- Lineups use each team's most recent complete five-player roster as a proxy, never the target-match roster.
  Missing history, missing metrics or an incomplete roster stays empty.
- 111 Kaggle maps were aligned on date, map, teams and winner. At least one side of 2 maps contains post-match
  statistics of the target map, and `2024-01-19 Eternal Fire vs MOUZ (Inferno)` was confirmed independently
  with per-map HLTV data. The frozen prefix is therefore a fixed benchmark, not a measurement of pre-match
  accuracy.
- Rating 2.0, 2.1 and 3.0 are not interchangeable. 3.0 is re-derived locally by round weighting and may differ
  from the rating published at the time of the match. Capture times are local file mtimes, not HLTV
  publication times.

## 4. Scripts

| Script | Role |
|---|---|
| `scripts/hltv_rating/plan_queue.py` | Queues Rating 3.0 pages by split (`warmup_history`, `inner_train`, `early_stop`, `val`) in date order, keeping only days before 2026-04-01 |
| `scripts/hltv_rating/bridge.py` | Local bridge on port 8767 that accepts a page from the browser session and rejects undersized, table-free and challenge pages |
| `scripts/hltv_rating/extract_rating.py` | Scans the saved page stores and writes `rating.json` / `rating.csv` with `mapstats_id`, `team`, `nickname`, `hltv_player_id`, `rating`, `rating_version` |
| `scripts/hltv_rating/coverage.py` | Reports candidate completion per split as `coverage.json` |
| `scripts/hltv_rating/package_dataset.py` | Copies the derived table and its manifest into `data/hltv_rating_v1/` |
| `scripts/hltv_rating/sanitize_cloudflare_pages.py` | Removes injected challenge-platform script tags and re-verifies every page with the real parser |
| `scripts/hltv_rating/normalize_line_endings.py` | Restores LF line endings so the recorded page hashes reproduce exactly |
| `scripts/basic_team_features.py` | Builds Elo, recent form, rest days and related base features from earlier match days |
| `scripts/roster_and_map_features.py` | Roster and map-pool features, again from earlier match days only |
| `scripts/team_and_opponent_strength.py` | Schedule-adjusted team strength fitted on prior history |
| `scripts/match_splits_and_metrics.py` | Chronological splits, metric summaries and file checksums |
| `scripts/experiment_known_map.py` | Development-only known-map benchmark on the frozen `clean_v3` snapshot |
| `scripts/train_m1_m2.py` | Trains or verifies the release M1 random forest and M2 logistic regression |
| `scripts/package_v2_handoff.py` | Builds the allowlisted, portable partner handoff bundle |

The Rating 3.0 lane is the only part that can run end to end from a fresh checkout once its saved pages are
placed under `temp/`. The series-level scripts are kept as the reference implementation of the M1/M2
pipeline; their inputs (`clean_v2`, `clean_v3`, the v9 manifest) are first-dataset artifacts that this branch
does not ship.

## 5. Repository layout

```text
MLproject/
├── README.md                     This document
├── requirements.txt              Dependency manifest for the scripts
├── data/                         Published datasets (section 1)
│   ├── kaggle_v2/                Frozen Kaggle v2 prefix
│   ├── map_v2_main/              Main map-level table, provenance and evidence
│   ├── map_v2_five_metrics/      Five-metric Rating 3.0 trial
│   ├── hltv_rating_v1/           HLTV Rating 3.0 per player per map
│   └── backfill_plan_ranked.json Ranked backfill candidates
├── scripts/                      Capture, feature and packaging scripts
│   └── hltv_rating/              Rating 3.0 queue, bridge, extraction, coverage, packaging
├── reports/                      Backfill and merge verification records
│   ├── hltv_browser_pilot/       Pilot capture: import report, rebuild impact, verification logs
│   ├── hltv_bulk/                Bulk capture: merged verification, regression, alias table, ID discovery
│   └── browser_headshots/        Headshot lane: import reports, column comparison, rate-limit record
└── tests/                        Automated tests for the feature builders
```

## 6. Environment and verification

Reference environment: **Windows x64, CPython 3.13.3**. Dependencies are pinned in the root
`requirements.txt` (numpy, pandas, scipy, scikit-learn, joblib, threadpoolctl, tzdata). From the project root:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\Activate.ps1
```

Integrity checking needs no network access and no extra data: every `manifest.json` lists the SHA-256, byte
size and row count of each file it describes, and `reports/` keeps the import, comparison and regression
records written when the tables were built.

```powershell
# Feature-builder tests; they create their own frames and need no shipped dataset
python -B -m unittest tests.test_known_map_experiment
```

```powershell
# Repackage the Rating 3.0 table from pages saved under temp/hltv_bulk (raw HTML is not committed)
python -B -m scripts.hltv_rating.package_dataset
```

The map-level tables themselves cannot be rebuilt from this branch alone: the build code was retired with the
first-dataset snapshots, and the delivered `data/` trees are the verified output. Treat them as frozen inputs
and compare any modification against the manifests.

## 7. Sources, licensing and limits

- **Kaggle v2.** `victorpicinin/counter-strike-2-hltv-match-data`, version 2, Apache 2.0; the archive and the
  upstream cleaner are identified by SHA-256 in `data/kaggle_v2/manifest.json`. The archive itself is not
  distributed here.
- **Series-level source data.** The Kaggle *Counter-Strike Pro Matches* records (originally scraped from HLTV)
  are CC BY-SA 4.0. `csgopred` source is MIT. Headshot patches come from public OpenCS2 replay data.
- **HLTV Rating 3.0.** Captured from public per-map scoreboards (`/stats/matches/mapstatsid/<id>`) with a
  manual browser session, one page at a time. Raw HTML (about 2.1 GB of mapstats pages and 1.25 GB of bulk
  pages) stays in `temp/` and is never committed.
- **Limits.** HLTV throttles and blocks automated access, so the backfill stopped at a small sample and the
  headshot lane covers only 29 mapstats pages. Grenade damage and both save statistics are not exposed on
  HLTV scoreboards, so they remain missing rather than zero. Rating 3.0 is partly a retrospective value, and
  the capture flows depend on the local HTML store, so they cannot be resumed from a fresh clone alone.
- **Use.** These tables are coursework material for offline analysis. Nothing here is a betting product, and
  no model output is a guarantee of match outcomes.

## 8. Relation to main

`main` holds the series-level delivery: `clean_v2` splits, five default tabular models plus a Siamese LSTM,
probability fusion, the 60% confidence gate, the offline dashboard, the series-level test-set results and the
`scripts/*` packages that produce them. This branch is not a snapshot of that pipeline: it forked from the
frozen M2 release, keeps the older flat `scripts/` layout, and carries the map-level tables instead of the
first-dataset artifacts.

The series-level scripts kept here report development-validation numbers only (M1 random forest, 31 features:
61.59% accuracy / 0.644188 log loss; M2 enhanced logistic regression, 41 features: 63.26% / 0.633779) and were
never evaluated on the test window; series-level test results are published on `main`. The map-level tables
use a different label unit on a different task, so their accuracy must not be compared with, or subtracted
from, the series-level results.
