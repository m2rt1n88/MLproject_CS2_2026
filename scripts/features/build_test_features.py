from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.features.basic_team_features import build_features
from data.cleaning.build_clean_match_dataset import SLOTS, clean, events_for_history, roster_flags  # noqa: F401
from scripts.core.match_splits_and_metrics import (PREDICTION_COLUMNS, ROOT, csv_checksum,
    prediction_table, probability_metrics, validate_predictions, verify_snapshot)
from scripts.features.roster_and_map_features import past_features
from scripts.features.team_and_opponent_strength import build as build_strength
from scripts.training.train_release_models import MODELS, predict

RAW = ROOT / "data/raw"
CLEAN = ROOT / "data/processed/clean_v2"
REPORT = ROOT / "reports/release"


def load_tiers() -> pd.Series:
    parts = []
    for tier in ("tier1", "tier2", "tier3"):
        ids = pd.read_csv(RAW / f"cs2_{tier}_games.csv", usecols=["match_id"]).match_id.unique()
        parts.append(pd.Series(tier, index=ids))
    return pd.concat(parts, verify_integrity=True)


def check_against_release(features: pd.DataFrame) -> None:
    """Rebuilt train/val features must match the released snapshot exactly."""
    for split in ("train", "val"):
        released = pd.read_csv(CLEAN / "logistic_regression_enhanced" / f"{split}.csv", parse_dates=["date"])
        rebuilt = features[features.split.eq(split)].reset_index(drop=True)
        if list(rebuilt.match_id) != list(released.match_id):
            raise SystemExit(f"{split}: row order or match set differs from the released snapshot")
        common = [c for c in released.columns if c in rebuilt.columns and c != "date"]
        bad = []
        for c in common:
            a, b = rebuilt[c], released[c]
            if a.dtype.kind in "fi" and b.dtype.kind in "fi":
                if not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, rtol=0, atol=1e-5):
                    bad.append(c)
            elif not a.astype(str).equals(b.astype(str)):
                bad.append(c)
        if bad:
            raise SystemExit(f"{split}: rebuilt features differ from the released snapshot, first 10 columns {bad[:10]}")
        print(f"  {split}: {len(rebuilt)} rows / {len(common)} columns identical to the released features", flush=True)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description='Build pre-match features for the final test period and score the frozen models.')
    ap.add_argument("--out-dir", default=str(REPORT), help="output directory, defaults to reports/release")
    out_dir = Path(ap.parse_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_snapshot()
    print("Rebuilding clean_v2 in memory (no files written)...", flush=True)
    m, maps, raw_maps, _ = clean(
        pd.read_csv(RAW / "cs2_all_tiers_games.csv", low_memory=False), load_tiers())
    print(f"  {len(m):,} matches; split = {m.split.value_counts().to_dict()}", flush=True)

    # All matches must be passed in so that the test-period history connects.
    print("Building pre-match features over every match...", flush=True)
    p0 = build_features(m, maps)
    p1 = past_features(m, maps, events_for_history(raw_maps, m))
    with threadpool_limits(limits=1):
        extra = build_strength(m, maps)
    features = (p0.merge(p1, on="match_id", validate="one_to_one")
                  .merge(extra, on="match_id", validate="one_to_one"))
    if len(features) != len(m):
        raise SystemExit("Feature rows do not match the number of matches")

    print("Comparing against the released train/val features:", flush=True)
    check_against_release(features)

    test = features[features.split.eq("test")].reset_index(drop=True)
    if len(test) != 2159:
        raise SystemExit(f"Test split should hold 2159 matches, got {len(test)}")
    print(f"test period {len(test):,} matches  {test.date.min().date()} -> {test.date.max().date()}", flush=True)

    for stage, name in MODELS.items():
        bundle = joblib.load(ROOT / "models" / stage / "model.joblib")
        if bundle.get("train_sha256") != csv_checksum(CLEAN / "logistic_regression_enhanced/train.csv"):
            raise SystemExit(f"{stage}: weights are not trained on the current clean_v2 snapshot, refusing to predict")
        p = predict(bundle, test)
        table = prediction_table(test, p, name)
        if list(table.columns) != PREDICTION_COLUMNS:
            raise SystemExit("Prediction table columns violate the protocol")
        validate_predictions(table, test)
        out = out_dir / f"{stage}_test.csv"
        table.to_csv(out, index=False)
        mt = probability_metrics(table)
        print(f"  {stage}  test n={len(table)}  acc={mt['acc']:.4f}  "
              f"logloss={mt['logloss']:.4f}  brier={mt['brier']:.4f}  -> {out.name}", flush=True)

    keep = ["match_id", "date", "split", "team1", "team2", "team1_won",
            "tier1", "tier2", "tier3", "bo_missing", "bo1", "bo3", "bo5"]
    test[[c for c in keep if c in test.columns]].to_csv(out_dir / "test_features.csv", index=False)
    (out_dir / "test_manifest.json").write_text(json.dumps({
        "source": "v9-clean-v2",
        "n_test": int(len(test)),
        "date_range": [str(test.date.min()), str(test.date.max())],
        "note": "Features are rebuilt online over all matches and then sliced; the train/val part matches the released snapshot column by column.",
    }, indent=2) + "\n", encoding="utf8")
    print("Done. The test split should be evaluated once; no tuning follows from it.", flush=True)


if __name__ == "__main__":
    main()
