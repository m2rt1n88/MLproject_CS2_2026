from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import tzdata  # noqa: F401  (timezone data for pandas)
from threadpoolctl import threadpool_limits

from scripts.features.basic_team_features import build_features, normalize_team
from data.cleaning.build_clean_match_dataset import clean, events_for_history
from scripts.core.match_splits_and_metrics import ROOT
from scripts.features.roster_and_map_features import past_features
from scripts.features.team_and_opponent_strength import build as build_strength
from scripts.core.confidence import decisions
from scripts.training.model_registry import LABELS, load_model, probabilities, model_names

RAW = ROOT / "data/raw"
CLEAN = ROOT / "data/processed/clean_v2"
FAKE_ID = 99_999_999
FAKE_DAY = "2026-10-31 23:59:00"


def load_tiers(extra_id: int | None = None, extra_tier: str = "tier1") -> pd.Series:
    parts = []
    for tier in ("tier1", "tier2", "tier3"):
        ids = pd.read_csv(RAW / f"cs2_{tier}_games.csv", usecols=["match_id"]).match_id.unique()
        parts.append(pd.Series(tier, index=ids))
    s = pd.concat(parts, verify_integrity=True)
    if extra_id is not None:
        s = pd.concat([s, pd.Series(extra_tier, index=[extra_id])])
    return s


def team_stats(matches: pd.DataFrame, team: str) -> dict:
    t = normalize_team(team)
    as1 = matches.team1.map(normalize_team).eq(t)
    as2 = matches.team2.map(normalize_team).eq(t)
    sel = matches[as1 | as2]
    wins = int(((as1 & matches.team1_won.eq(1)) | (as2 & matches.team1_won.eq(0))).sum())
    return {"matches": len(sel), "wins": wins,
            "win rate": wins / len(sel) if len(sel) else float("nan"),
            "first": sel.date.min() if len(sel) else None,
            "last": sel.date.max() if len(sel) else None}


def h2h(matches: pd.DataFrame, a: str, b: str) -> tuple[int, int]:
    a, b = normalize_team(a), normalize_team(b)
    m = matches.copy()
    m["n1"] = m.team1.map(normalize_team)
    m["n2"] = m.team2.map(normalize_team)
    sel = m[((m.n1 == a) & (m.n2 == b)) | ((m.n1 == b) & (m.n2 == a))]
    aw = int((((sel.n1 == a) & (sel.team1_won == 1)) | ((sel.n2 == a) & (sel.team1_won == 0))).sum())
    return len(sel), aw


def build_with_fake(a: str, b: str):
    """Insert a vs b as a hypothetical match into the raw table and run the full pipeline."""
    raw = pd.read_csv(RAW / "cs2_all_tiers_games.csv", low_memory=False)
    tpl = raw[raw.is_total.astype(bool)].iloc[0].copy()
    fake = tpl.copy()
    fake["match_id"] = FAKE_ID
    fake["game_id"] = -FAKE_ID
    fake["is_total"] = True
    fake["datetime"] = FAKE_DAY
    fake["team1"], fake["team2"] = a, b
    fake["team1_id"], fake["team2_id"] = -1, -2
    fake["score1_match"], fake["score2_match"] = 2, 1     # only feeds later history, never its own features
    fake["bestOf"] = 3
    fake["tournament"] = "HYPOTHETICAL"
    for c in [f"team{t}_player{i}{suf}" for t in (1, 2) for i in range(1, 6)
              for suf in ("_id", "_adr", "_kast")]:
        if c in fake.index:
            fake[c] = np.nan
    raw2 = pd.concat([raw, fake.to_frame().T], ignore_index=True)
    raw2 = raw2.astype({c: raw[c].dtype for c in raw.columns if c in raw2.columns and c != "datetime"}, errors="ignore")

    m, maps, raw_maps, _ = clean(raw2, load_tiers(FAKE_ID, "tier1"))
    p0 = build_features(m, maps)
    p1 = past_features(m, maps, events_for_history(raw_maps, m))
    with threadpool_limits(limits=1):
        extra = build_strength(m, maps)
    feats = (p0.merge(p1, on="match_id", validate="one_to_one")
               .merge(extra, on="match_id", validate="one_to_one"))
    return feats[feats.match_id.eq(FAKE_ID)].reset_index(drop=True), m


def main():
    parser = argparse.ArgumentParser(description='Pre-match win probability for any two teams through the real feature pipeline.')
    parser.add_argument('team1', nargs='?')
    parser.add_argument('team2', nargs='?')
    parser.add_argument('--list', dest='query', help='search team names by keyword')
    parser.add_argument('--model', choices=['all', 'all-variants', *LABELS], default='logistic_regression_enhanced')
    parser.add_argument('--confidence-threshold', type=float, default=.60)
    args = parser.parse_args()
    decisions([], args.confidence_threshold)
    if args.query is not None:
        raw = pd.read_csv(RAW/'cs2_all_tiers_games.csv', usecols=['team1', 'team2'])
        names = pd.unique(pd.concat([raw.team1, raw.team2]).dropna())
        print('\n'.join(sorted(n for n in names if args.query.casefold() in n.casefold())))
        return
    if args.team1 is None or args.team2 is None:
        parser.error('provide two teams, or use --list with a keyword')
    a, b = args.team1, args.team2
    models = {name: load_model(name) for name in model_names(args.model)}

    feats_all, matches = build_with_fake(a, b)
    row = feats_all.iloc[[0]]
    matches = matches.loc[~matches.match_id.eq(FAKE_ID)]  # the hypothetical result must not enter any record

    print(f"hypothetical match  {a}  vs  {b}")
    print("-" * 66)
    for t in (a, b):
        s = team_stats(matches, t)
        if s["matches"] == 0:
            print(f"  {t:<24} no match found in the dataset")
            continue
        print(f"  {t:<24} {s['matches']:>4} matches  win rate {s['win rate']:.1%}  "
              f"{s['first'].date()} -> {s['last'].date()}")

    n, aw = h2h(matches, a, b)
    print(f"\n  head to head: {n} match(es)" + (f" ({a} won {aw})" if n else " (never met)"))

    print("\n  current state (through 2026-10-30):")
    for side, name in ((1, a), (2, b)):
        elo = row[f"team{side}_elo"].iloc[0]
        pm = row[f"team{side}_prior_matches"].iloc[0]
        ov = row[f"team{side}_last_overlap"].iloc[0]
        adr = row[f"team{side}_prior_adr"].iloc[0]
        print(f"    {name:<22} Elo {elo:7.1f}   matches {int(pm):>4}   "
              f"roster overlap {ov if pd.notna(ov) else float('nan'):.2f}   "
              f"ADR {adr if pd.notna(adr) else float('nan'):.1f}")

    print("\n" + "-" * 66)
    print(f"  decision threshold: {args.confidence_threshold:.0%}")
    for name, model in models.items():
        result = decisions(probabilities(model, row), args.confidence_threshold).iloc[0]
        print(f"  {LABELS[name]}: {a} {result.p_team1:.2%} / {b} {1-result.p_team1:.2%}")
        if result.accepted:
            winner = a if result.predicted_team == 1 else b
            print(f"    -> {winner} wins (confidence {result.confidence:.2%})")
        else:
            print(f"    -> abstain (confidence {result.confidence:.2%})")
    print("-" * 66)
    print("\nThe match never happened, but the inputs are not synthetic: both teams' state is real through")
    print("2026-10-30, as are the head-to-head record, map pool and roster stability. Only the format (BO3)")
    print("and the tier (tier 1) are assumed.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
