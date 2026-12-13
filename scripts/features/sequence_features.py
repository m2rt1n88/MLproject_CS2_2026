from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from scripts.features.basic_team_features import normalize_team
from scripts.core.match_splits_and_metrics import ROOT, csv_checksum

MATCHES = ROOT / 'data/processed/clean_v2/matches.csv'
MANIFEST = ROOT / 'data/processed/clean_v2/manifest.json'
TIERS = ('tier1', 'tier2', 'tier3')
# One step: that earlier match from this side's point of view (all known after it, always before the current match)
STEP_FEATURES = ['won', 'map_margin', 'opp_minus_own_elo', 'own_elo', 'log_days',
                 'tier1', 'tier2', 'tier3', 'roster_overlap', 'roster_missing']
# Current pre-match values per side: Elo now, log prior matches, any history at all
TEAM_FEATURES = ['elo_now', 'log_prior', 'has_history']
CONTEXT_FEATURES = list(TIERS)        # tournament tier of this match, symmetric between the two sides


def default_k() -> float:
    path = ROOT / 'reports/elo_validation.json'
    if path.is_file():
        return float(json.loads(path.read_text(encoding='utf8'))['selected_k'])
    return 32.0


def load_matches() -> pd.DataFrame:
    """Read clean_v2/matches.csv across all splits, verify the checksum and sort by (date, match_id)."""
    manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
    if csv_checksum(MATCHES) != manifest['files']['matches.csv']:
        raise ValueError('clean_v2/matches.csv does not match the manifest')
    m = pd.read_csv(MATCHES, parse_dates=['date'])
    if not m.match_id.is_unique:
        raise ValueError('Duplicate match IDs')
    return m.sort_values(['date', 'match_id'], kind='mergesort').reset_index(drop=True)


def lineup(row, side: int) -> frozenset:
    ids = (getattr(row, f'team{side}_player{i}_id') for i in range(1, 6))
    return frozenset(int(i) for i in ids if pd.notna(i))


def build_sequences(matches: pd.DataFrame, n_steps: int = 20, k: float | None = None) -> dict:
    """Return arrays sorted by (date, match_id); axis 1 is (team1, team2) in the original orientation.

    seq (n,2,N,F) - mask (n,2,N) - length (n,2) - gap (n,2,N) - team (n,2,S) - ctx (n,C) - match_id/team1/team2/day
    """
    k = default_k() if k is None else float(k)
    m = matches.copy()
    m['date'] = pd.to_datetime(m['date'])
    m = m.sort_values(['date', 'match_id'], kind='mergesort').reset_index(drop=True)
    if not m.match_id.is_unique:
        raise ValueError('Duplicate match IDs')
    n, F = len(m), len(STEP_FEATURES)
    seq = np.zeros((n, 2, n_steps, F), np.float32)
    mask = np.zeros((n, 2, n_steps), bool)
    length = np.zeros((n, 2), np.int64)
    gap = np.full((n, 2, n_steps), -1, np.int64)
    team = np.zeros((n, 2, len(TEAM_FEATURES)), np.float32)
    ctx = np.zeros((n, len(CONTEXT_FEATURES)), np.float32)
    names = np.empty((n, 2), object)

    ratings = defaultdict(lambda: 1500.0)
    history = defaultdict(list)       # team -> [(day, won, margin, own_elo, opp_elo, tier, lineup)]
    last_full = {}                    # team -> most recent complete five-player roster from an earlier match day
    days = m['date'].dt.normalize()
    pos = 0
    for day, group in m.groupby(days, sort=True):
        pending = []
        for r in group.itertuples(index=False):
            a, b = normalize_team(r.team1), normalize_team(r.team2)
            if a == b:
                raise ValueError(f'Same normalized team in match {r.match_id}')
            if r.tier not in TIERS:
                raise ValueError(f'Unknown tier in match {r.match_id}')
            names[pos] = a, b
            ctx[pos, TIERS.index(r.tier)] = 1.0
            for side, key in enumerate((a, b)):
                past = history[key]
                ref = last_full.get(key)
                team[pos, side] = ((ratings[key] - 1500.0) / 400.0, np.log1p(len(past)) / 5.0,
                                   float(len(past) > 0))
                window = past[-n_steps:]
                length[pos, side] = len(window)
                for t, (d, won, margin, own, opp, tier, ids) in enumerate(window):
                    lag = (day - d).days            # history holds earlier match days only, so lag >= 1
                    overlap = len(ids & ref) / 5.0 if ref is not None else 0.0
                    missing = float(ref is None or len(ids) < 5)
                    seq[pos, side, t] = (2.0 * won - 1.0, margin, (opp - own) / 400.0,
                                         (own - 1500.0) / 400.0, np.log1p(lag) / 6.0,
                                         *[float(tier == x) for x in TIERS], overlap, missing)
                    mask[pos, side, t] = True
                    gap[pos, side, t] = lag
            # Result fields only enter the pending queue and become history after the day is complete
            won = int(r.team1_won)
            margin = float(np.nan_to_num((r.score1 - r.score2) / max(r.score1 + r.score2, 1)))
            pending.append((a, b, won, margin, ratings[a], ratings[b], r.tier, lineup(r, 1), lineup(r, 2)))
            pos += 1
        # Every sequence for the day is built; history, Elo and rosters update only now (same-day matches stay invisible to each other).
        base, delta = {}, defaultdict(float)
        for a, b, won, margin, ra, rb, tier, la, lb in pending:
            expected = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
            for key, out, exp, own, opp, sign, ids in ((a, won, expected, ra, rb, 1.0, la),
                                                       (b, 1 - won, 1 - expected, rb, ra, -1.0, lb)):
                base[key] = own
                delta[key] += k * (out - exp)
                history[key].append((day, out, sign * margin, own, opp, tier, ids))
                if len(ids) == 5:
                    last_full[key] = ids
        for key, value in base.items():
            ratings[key] = value + delta[key]

    return dict(match_id=m.match_id.to_numpy(), team1=names[:, 0], team2=names[:, 1],
                day=days.to_numpy(), seq=seq, mask=mask, length=length, gap=gap,
                team=team, ctx=ctx, n_steps=n_steps, elo_k=k)


def positions(data: dict, match_ids) -> np.ndarray:
    """Map match_id to its row position in the build_sequences output; raise when a match is missing."""
    pos = pd.Index(data['match_id']).get_indexer(pd.Index(match_ids))
    if (pos < 0).any():
        raise ValueError('Some matches are missing from the sequence source')
    return pos
