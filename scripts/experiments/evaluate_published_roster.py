"""Evaluate timestamped monthly roster proxies without reading the target match's lineup.

Needs data/reference/valve_global_monthly/ (Valve monthly ranking snapshots), which is not
shipped with the project; re-download it before rerunning this experiment.
"""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.core.confidence import decisions
from scripts.core.match_splits_and_metrics import (
    EXPECTED_COUNTS, ROOT, chronological_folds, csv_checksum, prediction_table,
    probability_metrics, split_matches, validate_predictions,
)

CLEAN = ROOT / 'data/processed/clean_v3'
REFERENCE = ROOT / 'data/reference/valve_global_monthly'
RELEASE = ROOT / 'reports/release'
OUT = ROOT / 'reports/published_roster_proxy'
SNAPSHOT_MAX_AGE = pd.Timedelta(days=45)
LINEUP_MAX_AGE = pd.Timedelta(days=30)
ADR_MAX_AGE = pd.Timedelta(days=180)
MIN_OVERLAP = 3
MIN_PLAYER_MAPS = 3
ADR_PRIOR = 75.
ADR_PRIOR_MAPS = 5
RIDGE = .03
BOOTSTRAPS = 2000
SEED = 20261201
SLOTS = {side: [f'team{side}_player{i}_id' for i in range(1, 6)] for side in (1, 2)}
VARIANTS = {'roster': ['adr_change_diff', 'continuity_diff'], 'points': ['points_diff'],
            'roster_plus_points': ['adr_change_diff', 'continuity_diff', 'points_diff']}


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def nick_to_id(players):
    """Resolve only exact, globally unambiguous nicknames; no fuzzy or future-match joins."""
    links = defaultdict(set)
    for pid, name in players[['player_id', 'player_name']].dropna().itertuples(index=False, name=None):
        nick = norm(name.split(' (', 1)[0].split(', ', 1)[0])
        if nick:
            links[nick].add(int(pid))
    return {nick: next(iter(ids)) for nick, ids in links.items() if len(ids) == 1}


def prepare_snapshots(points, sources, public_pushes, nick_ids):
    """Do not substitute a Git commit time for independently recorded public-push evidence."""
    sources = sources.copy()
    sources['published'] = pd.to_datetime(sources.main_push_utc, utc=True).dt.tz_localize(None)
    sources['committed'] = pd.to_datetime(sources.commit_utc, utc=True).dt.tz_localize(None)
    if sources.date.duplicated().any() or points.date.isna().any() or set(points.date) != set(sources.date):
        raise ValueError('Invalid snapshot date mapping')
    sources = sources.dropna(subset=['published']).sort_values('published')
    recorded_pushes = pd.to_datetime(public_pushes.loc[public_pushes.ref.eq('refs/heads/main'), 'created_at'],
                                     utc=True).dt.tz_localize(None)
    if (sources.published.duplicated().any() or not sources.published.ge(sources.committed).all()
            or not sources.published.isin(recorded_pushes).all()):
        raise ValueError('Invalid or unmatched public push timestamp')
    result = []
    for record in sources.itertuples(index=False):
        block = points.loc[points.date.eq(record.date)].copy()
        if len(block) != record.teams:
            raise ValueError(f'Wrong size for snapshot {record.date}')
        block['key'] = block.team.map(norm)
        # A team label can occur with multiple different lineups: don't pick one by rank.
        rows = block.loc[~block.key.duplicated(keep=False)]
        teams = {}
        for r in rows.itertuples(index=False):
            ids = frozenset(nick_ids.get(norm(n)) for n in r.roster.split(','))
            if len(r.roster.split(',')) == 5 and len(ids) == 5 and None not in ids:
                teams[r.key] = (ids, float(r.points))
        result.append((record.published, teams))
    return result


def roster_features(matches, stats, snapshots):
    """Both teams must join to unique published rosters and to recent, earlier-day history."""
    if matches.match_id.duplicated().any() or stats.player_id.isna().any() or not np.isfinite(stats.adr).all():
        raise ValueError('Invalid historical match or stat rows')
    expected = stats.match_id.map(matches.set_index('match_id').date)
    if not stats.date.eq(expected).all():
        raise ValueError('Player stats must align to match date')
    daily_stats = {day: group for day, group in stats.groupby(stats.date.dt.normalize())}
    adr_history = defaultdict(deque)
    lineup_history = {}
    result = []
    snapshot_index = -1

    def compare(team, teams, day):
        if team not in teams or team not in lineup_history:
            return None
        ids, points = teams[team]
        previous_day, previous = lineup_history[team]
        overlap = len(ids & previous)
        if day - previous_day > LINEUP_MAX_AGE or overlap < MIN_OVERLAP:
            return None
        incoming, outgoing = ids - previous, previous - ids
        talent = {}
        for pid in incoming | outgoing:
            recent = adr_history[pid]
            while recent and day - recent[0][0] > ADR_MAX_AGE:
                recent.popleft()
            if len(recent) < MIN_PLAYER_MAPS:
                return None
            talent[pid] = (sum(adr for _, adr in recent) + ADR_PRIOR_MAPS * ADR_PRIOR) / (len(recent) + ADR_PRIOR_MAPS)
        adr_change = (sum(talent[i] for i in sorted(incoming)) - sum(talent[i] for i in sorted(outgoing))) / 5
        return ids, points, adr_change, overlap

    ordered = matches.sort_values(['date', 'match_id'])
    for day, matches_today in ordered.groupby(ordered.date.dt.normalize()):
        while snapshot_index + 1 < len(snapshots) and snapshots[snapshot_index+1][0] < day:
            snapshot_index += 1
        published, teams = snapshots[snapshot_index] if snapshot_index >= 0 else (pd.NaT, {})
        fresh = pd.notna(published) and day - published <= SNAPSHOT_MAX_AGE
        checked = {}
        updates = defaultdict(set)
        for row in matches_today.itertuples(index=False):
            left, right = norm(row.team1), norm(row.team2)
            if fresh:
                for team in (left, right):
                    if team not in checked:
                        checked[team] = compare(team, teams, day)
            a, b = checked.get(left), checked.get(right)
            matched = bool(a and b and not (a[0] & b[0]))
            changed = matched and min(a[3], b[3]) < 5
            result.append((row.match_id, published if fresh else pd.NaT, matched, changed,
                           a[2] - b[2] if changed else 0., a[3] - b[3] if changed else 0.,
                           a[1] - b[1] if changed else 0.))
            # Only stage the target lineups. Updates won't be visible until after this entire day.
            for side, team in [(1, left), (2, right)]:
                ids = frozenset(int(p) for c in SLOTS[side] if pd.notna(p := getattr(row, c)) and p > 0)
                if len(ids) == 5:
                    updates[team].add(ids)
        for team, sets in updates.items():
            if len(sets) == 1:
                lineup_history[team] = (day, next(iter(sets)))
            else:
                lineup_history.pop(team, None)
        if day in daily_stats:
            for row in daily_stats[day].itertuples(index=False):
                adr_history[row.player_id].append((day, row.adr))
    return pd.DataFrame(result, columns=['match_id', 'snapshot_published', 'both_matched', 'roster_differs',
        'adr_change_diff', 'continuity_diff', 'points_diff']).set_index('match_id')


def fit_offset(base, x, y):
    if len(y) == 0:
        raise ValueError('No training rows with safely matched changes')
    scale = np.sqrt(np.mean(x**2, axis=0))
    scale[scale == 0] = 1.
    x = x / scale
    z = logit(np.clip(base, 1e-12, 1 - 1e-12))

    def loss(beta):
        score = z + x @ beta
        f = np.mean(np.logaddexp(0., score) - y * score) + RIDGE / 2 * (beta @ beta)
        g = x.T @ (expit(score) - y) / len(y) + RIDGE * beta
        return f, g

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'gtol': 1e-9, 'ftol': 1e-13})
    if not fit.success or np.linalg.norm(fit.jac, ord=np.inf) > 1e-6:
        raise RuntimeError(f'Offset optimizer did not converge: {fit.message}')
    return {'scale': scale.tolist(), 'coef': fit.x.tolist()}


def evaluate_policy(base, x, mask, fit):
    q = base.copy()
    q[mask] = expit(logit(np.clip(base[mask], 1e-12, 1 - 1e-12)) + (x[mask] / fit['scale']) @ fit['coef'])
    return q


def paired(base, q, rows):
    change = ((q > .5) == rows.team1_won).astype(int) - ((base > .5) == rows.team1_won).astype(int)
    daily = pd.DataFrame(dict(day=rows.date.dt.normalize(), change=change, n=1)).groupby('day').sum().to_numpy()
    sample = daily[np.random.default_rng(SEED).integers(len(daily), size=(BOOTSTRAPS, len(daily)))].sum(axis=1)
    return dict(wrong_to_right=int((change == 1).sum()), right_to_wrong=int((change == -1).sum()),
                accuracy_ci=np.quantile(sample[:, 0] / sample[:, 1], [.025, .975]).tolist())


def main(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new output directory: {out}')
    paths = [CLEAN / f for f in ['manifest.json', 'matches.csv', 'player_stats.csv']]
    paths += [REFERENCE / f for f in ['sources.csv', 'points.csv']]
    paths += [ROOT / 'data/raw/players.csv', ROOT / 'data/v9_manifest.json']
    push_file = REFERENCE / 'public_pushes.csv'
    paths += [push_file]
    paths += [RELEASE / f'logistic_regression_enhanced_{split}.csv' for split in ['oof', 'val', 'test']]
    hashes = {path.relative_to(ROOT).as_posix(): csv_checksum(path) for path in paths}
    clean_manifest = json.loads(paths[0].read_text(encoding='utf8'))
    v9 = json.loads(paths[6].read_text(encoding='utf8'))
    if clean_manifest['version'] != 'v9-clean-v3' or clean_manifest['counts'] != EXPECTED_COUNTS:
        raise ValueError('Unexpected clean-v3 snapshot')
    for path, source in [(paths[1], clean_manifest['files']['matches.csv']),
                         (paths[2], clean_manifest['files']['player_stats.csv']),
                         (paths[5], v9['files']['data/raw/players.csv'])]:
        if hashes[path.relative_to(ROOT).as_posix()] != source:
            raise ValueError(f'Unexpected snapshot checksum: {path}')
    cols = ['match_id', 'date', 'team1', 'team2', *SLOTS[1], *SLOTS[2]]
    matches = split_matches(pd.read_csv(paths[1], usecols=[*cols, 'team1_won']))
    if matches.split.value_counts().to_dict() != EXPECTED_COUNTS:
        raise ValueError('Wrong chronological match counts')
    stats = pd.read_csv(paths[2], parse_dates=['date'], usecols=['match_id', 'date', 'player_id', 'adr'])
    names = nick_to_id(pd.read_csv(paths[5]))
    snapshots = prepare_snapshots(pd.read_csv(paths[4], keep_default_na=False), pd.read_csv(paths[3]), pd.read_csv(push_file), names)
    features = roster_features(matches[cols], stats, snapshots)
    train = matches.loc[matches.split.eq('train')]
    held = pd.concat([train.iloc[j] for _, j in chronological_folds(train)], ignore_index=True)

    def inputs(rows, split):
        probabilities = pd.read_csv(RELEASE / f'logistic_regression_enhanced_{split}.csv', float_precision='round_trip')
        aligned = validate_predictions(probabilities, rows)
        if not aligned.model.eq('logistic_regression_enhanced_clean_retuned').all():
            raise ValueError(f'Unexpected release model for {split}')
        return aligned.p_team1.to_numpy(), features.loc[rows.match_id].reset_index(drop=True)

    p, f = inputs(held, 'oof')
    mask = f.roster_differs.to_numpy()
    fits = {name: fit_offset(p[mask], f.loc[mask, cols].to_numpy(), held.team1_won.to_numpy()[mask])
            for name, cols in VARIANTS.items()}
    outputs, summaries, comparisons = [], [], {}
    coverage = {'oof': dict(n=len(held), fresh=int(f.snapshot_published.notna().sum()), matched=int(f.both_matched.sum()), changed=int(mask.sum()))}
    for split in ('val', 'test'):
        rows = matches.loc[matches.split.eq(split)].reset_index(drop=True)
        p, f = inputs(rows, split)
        mask = f.roster_differs.to_numpy()
        coverage[split] = dict(n=len(rows), fresh=int(f.snapshot_published.notna().sum()),
                               matched=int(f.both_matched.sum()), changed=int(mask.sum()))
        q = {name: evaluate_policy(p, f[cols].to_numpy(), mask, fits[name]) for name, cols in VARIANTS.items()}
        low = ~decisions(p).accepted.to_numpy()
        eligible_low = mask & low
        q['roster_low_only'] = np.where(eligible_low, q['roster'], p)
        coverage[split]['changed_low'] = int(eligible_low.sum())
        comparisons[split] = {}
        export = rows[['match_id', 'split', 'team1_won']].join(f).assign(baseline_low=low)
        for name, prob in {'baseline': p, **q}.items():
            metrics = probability_metrics(prediction_table(rows, prob, name))
            correct = (prob > .5) == rows.team1_won.to_numpy()
            active = (eligible_low if name == 'roster_low_only' else mask) if name != 'baseline' else np.zeros(len(rows), dtype=bool)
            assert np.array_equal(p[~active], prob[~active])
            summaries.append(dict(split=split, model=name, **coverage[split], active=int(active.sum()), coverage=1.,
                                  correct=int(correct.sum()), accuracy=metrics['acc'], logloss=metrics['logloss'],
                                  changed_accuracy=float(correct[mask].mean()) if mask.any() else None,
                                  active_baseline_errors=int((((p > .5) != rows.team1_won.to_numpy()) & active).sum())))
            comparisons[split][name] = paired(p, prob, rows)
            export[f'p_{name}'] = prob
            export[f'pick_{name}'] = np.where(prob > .5, 1, 2)
        outputs.append(export)
    if any(csv_checksum(ROOT / path) != sha for path, sha in hashes.items()):
        raise ValueError('Input changed during evaluation')
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(summaries)
    result.to_csv(out / 'summary.csv', index=False)
    pd.concat(outputs, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    (out / 'run.json').write_text(json.dumps(dict(test_status='previously inspected historical test; not a fresh blind test',
        protocol='published monthly proxies, no target-day lineup or stats; coefficients fit on train OOF only',
        timing=dict(first_public_push=str(snapshots[0][0]), last_public_push=str(snapshots[-1][0]), publications=len(snapshots),
            max_snapshot_age_days=SNAPSHOT_MAX_AGE.days, max_past_lineup_age_days=LINEUP_MAX_AGE.days,
            max_adr_age_days=ADR_MAX_AGE.days), min_overlap=MIN_OVERLAP, min_player_maps=MIN_PLAYER_MAPS,
        adr_prior=ADR_PRIOR, adr_prior_maps=ADR_PRIOR_MAPS, ridge=RIDGE, bootstraps=BOOTSTRAPS, seed=SEED,
        coverage=coverage, columns=VARIANTS, fit=fits, paired=comparisons, inputs=hashes), indent=2) + '\n', encoding='utf8')
    print(result.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    main(parser.parse_args().out)
