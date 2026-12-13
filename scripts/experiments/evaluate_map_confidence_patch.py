"""Frozen-baseline experiment: patch uncertain predictions using past map-specific Elo."""

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.features.basic_team_features import ELO_HALF_LIFE_DAYS, ELO_K, normalize_team
from scripts.core.confidence import DEFAULT_THRESHOLD, decisions
from scripts.core.match_splits_and_metrics import (
    EXPECTED_COUNTS, ROOT, chronological_folds, csv_checksum, prediction_table,
    probability_metrics, split_matches, validate_predictions,
)

CLEAN = ROOT / 'data/processed/clean_v2'
RELEASE = ROOT / 'reports/release'
OUT = ROOT / 'reports/map_confidence_patch'
BASELINE_MODEL = 'logistic_regression_enhanced_clean_retuned'
LOOKBACK_DAYS = 180
MIN_GAMES_PER_TEAM_MAP = 3
MIN_SHARED_MAPS = 2
SUPPORT_SHRINK = 5
RIDGE = .01
BOOTSTRAPS = 2000
SEED = 20261201


def map_matchup_features(matches, maps):
    """Historical shared-map Elo edge; today's maps update the history only after scoring."""
    matches = matches.assign(team1=matches.team1.map(normalize_team), team2=matches.team2.map(normalize_team))
    maps = maps.assign(team1=maps.team1.map(normalize_team), team2=maps.team2.map(normalize_team))
    if matches.match_id.isna().any() or matches.match_id.duplicated().any() or matches.team1.eq(matches.team2).any():
        raise ValueError('Expected unique matches between distinct teams')
    if maps.map_name.isna().any() or maps.duplicated(['match_id', 'map_name']).any() or not maps.team1_won_map.isin([0, 1]).all():
        raise ValueError('Invalid map records')
    aligned = matches.set_index('match_id').reindex(maps.match_id).reset_index(drop=True)
    if not (maps.team1.eq(aligned.team1).all() and maps.team2.eq(aligned.team2).all()
            and maps.date.dt.normalize().eq(aligned.date.dt.normalize()).all()):
        raise ValueError('Map records do not match the date or team orientation of their series')
    by_match = defaultdict(list)
    for match_id, name, won in maps[['match_id', 'map_name', 'team1_won_map']].itertuples(index=False, name=None):
        by_match[match_id].append((name, int(won)))

    ratings = defaultdict(dict)
    histories = defaultdict(lambda: defaultdict(deque))
    features = []
    window = pd.Timedelta(days=LOOKBACK_DAYS)

    def rating(team, name, day):
        previous, last_day = ratings[team].get(name, (1500., day))
        return 1500. + (previous - 1500.) * .5 ** ((day - last_day).days / ELO_HALF_LIFE_DAYS)

    ordered = matches.sort_values(['date', 'match_id'])
    for day, group in ordered.groupby(ordered.date.dt.normalize()):
        cutoff = day - window
        counts = {}
        for team in set(group.team1) | set(group.team2):
            counts[team] = {}
            for name, days in histories[team].items():
                while days and days[0] < cutoff:
                    days.popleft()
                if days:
                    counts[team][name] = len(days)
        today = list(group[['match_id', 'team1', 'team2']].itertuples(index=False, name=None))
        for match_id, a, b in today:
            ca, cb = counts[a], counts[b]
            total_a, total_b = sum(ca.values()), sum(cb.values())
            names = [m for m in sorted(ca.keys() & cb.keys()) if min(ca[m], cb[m]) >= MIN_GAMES_PER_TEAM_MAP]
            edge = 0.
            if len(names) >= MIN_SHARED_MAPS:
                # Either team's historical usage can make a map relevant; thin map evidence shrinks toward neutral.
                mass = np.array([.5 * (ca[m] / total_a + cb[m] / total_b) for m in names])
                support = np.array([min(ca[m], cb[m]) for m in names])
                delta = np.array([rating(a, m, day) - rating(b, m, day) for m in names])
                edge = float(np.average(delta * support / (support + SUPPORT_SHRINK), weights=mass))
            features.append((match_id, edge, len(names)))
        daily_delta = defaultdict(float)
        for match_id, a, b in today:
            for name, won in by_match[match_id]:
                ra, rb = rating(a, name, day), rating(b, name, day)
                update = ELO_K * (won - 1 / (1 + 10 ** ((rb - ra) / 400.)))
                daily_delta[a, name] += update
                daily_delta[b, name] -= update
                histories[a][name].append(day)
                histories[b][name].append(day)
        for (team, name), delta in daily_delta.items():
            ratings[team][name] = (rating(team, name, day) + delta, day)
    return pd.DataFrame(features, columns=['match_id', 'map_edge', 'supported_maps']).set_index('match_id')


def eligible_inputs(base, edge, supported_maps):
    base, edge, support = np.asarray(base, float), np.asarray(edge, float), np.asarray(supported_maps)
    if edge.shape != base.shape or support.shape != base.shape or not np.isfinite(edge).all():
        raise ValueError('Expected one finite map edge and map count per probability')
    low = ~decisions(base, DEFAULT_THRESHOLD).accepted.to_numpy()
    return base, edge, low, low & (support >= MIN_SHARED_MAPS)


def logit(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def fit_patch(base, edge, supported_maps, labels):
    """One signed correction on frozen OOF logits, intercept-free and L2-regularized."""
    base, edge, _, route = eligible_inputs(base, edge, supported_maps)
    y = np.asarray(labels)
    if y.shape != base.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('Expected one binary label per match')
    if not route.any() or not np.any(edge[route]):
        raise ValueError('Patch training has no eligible map signal')
    scale = float(np.sqrt(np.mean(edge[route] ** 2)))
    x, z = np.where(route, edge / scale, 0.), logit(base)
    # The gradient is strictly increasing with one root; deterministic bisection needs no optimizer dependency.
    bound = float(np.mean(np.abs(x)) / RIDGE + 1.)
    left, right = -bound, bound
    for _ in range(60):
        beta = (left + right) / 2
        gradient = np.mean(x * (sigmoid(z + beta * x) - y)) + RIDGE * beta
        if gradient > 0:
            right = beta
        else:
            left = beta
    return dict(scale=scale, coefficient=(left + right) / 2, n=len(base), eligible=int(route.sum()))


def apply_patch(base, edge, supported_maps, model):
    base, edge, low, eligible = eligible_inputs(base, edge, supported_maps)
    changed = base.copy()
    route = eligible & (edge != 0) & (model['coefficient'] != 0)
    changed[route] = sigmoid(logit(base[route]) + model['coefficient'] * edge[route] / model['scale'])
    return changed, low, eligible


def confidence_recheck(p, base, y, dates):
    now, old = (p > .5) == y, (base > .5) == y
    ll = np.logaddexp(0., np.where(y == 1, -logit(p), logit(p)))
    old_ll = np.logaddexp(0., np.where(y == 1, -logit(base), logit(base)))
    daily = pd.DataFrame(dict(day=dates.dt.normalize(), accuracy=now.astype(int) - old, logloss=ll - old_ll, n=1)).groupby('day').sum().to_numpy()
    rng = np.random.default_rng(SEED)
    totals = daily[rng.integers(len(daily), size=(BOOTSTRAPS, len(daily)))].sum(axis=1)
    interval = np.quantile(totals[:, :2] / totals[:, 2, None], [.025, .975], axis=0)
    return dict(n=len(p), baseline_correct=int(old.sum()), patch_correct=int(now.sum()),
        wrong_to_right=int((now & ~old).sum()), right_to_wrong=int((old & ~now).sum()),
        delta_accuracy=float(now.mean() - old.mean()), accuracy_ci=interval[:, 0].tolist(),
        delta_logloss=float(np.mean(ll - old_ll)), logloss_ci=interval[:, 1].tolist())


def main(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new output directory: {out}')
    hashes = {}
    manifest_path = CLEAN / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['version'] != 'v9-clean-v2' or manifest['counts'] != EXPECTED_COUNTS:
        raise ValueError('Unsupported clean snapshot')
    hashes[manifest_path.relative_to(ROOT).as_posix()] = csv_checksum(manifest_path)
    for name in ('matches.csv', 'maps.csv'):
        path = CLEAN / name
        hashes[path.relative_to(ROOT).as_posix()] = csv_checksum(path)
        if hashes[path.relative_to(ROOT).as_posix()] != manifest['files'][name]:
            raise ValueError(f'Wrong clean snapshot: {name}')
    cols = ['match_id', 'date', 'team1', 'team2']
    raw = pd.read_csv(CLEAN / 'matches.csv', usecols=[*cols, 'split', 'team1_won'])
    matches = split_matches(raw)
    if matches.split.value_counts().to_dict() != EXPECTED_COUNTS or not np.array_equal(
            raw.set_index('match_id').loc[matches.match_id, 'split'], matches.split):
        raise ValueError('Mismatch in fixed chronological splits')
    maps = pd.read_csv(CLEAN / 'maps.csv', usecols=[*cols, 'map_name', 'team1_won_map'], parse_dates=['date'])
    if len(maps) != manifest['map_rows']:
        raise ValueError('Wrong number of historical maps')
    features = map_matchup_features(matches[cols], maps)
    train = matches.loc[matches.split.eq('train')]
    oof = pd.concat([train.iloc[j] for _, j in chronological_folds(train)], ignore_index=True)

    def inputs(split, rows):
        source = RELEASE / f'logistic_regression_enhanced_{split}.csv'
        hashes[source.relative_to(ROOT).as_posix()] = csv_checksum(source)
        original = validate_predictions(pd.read_csv(source, float_precision='round_trip'), rows)
        if not original.model.eq(BASELINE_MODEL).all():
            raise ValueError(f'Unexpected baseline for {split}')
        info = features.loc[rows.match_id]
        return original.p_team1.to_numpy(), info.map_edge.to_numpy(), info.supported_maps.to_numpy()

    model = fit_patch(*inputs('oof', oof), oof.team1_won.to_numpy())
    summaries, outputs, comparisons = [], [], {}
    for split in ('val', 'test'):
        rows = matches.loc[matches.split.eq(split)].reset_index(drop=True)
        base, edge, support = inputs(split, rows)
        p, low, eligible = apply_patch(base, edge, support, model)
        y = rows.team1_won.to_numpy()
        full = np.ones(len(rows), dtype=bool)
        comparisons[split] = {key: confidence_recheck(p[mask], base[mask], y[mask], rows.date[mask])
                              for key, mask in [('full', full), ('baseline_low', low), ('eligible', eligible)] if mask.any()}
        verdicts = decisions(p)
        assert np.array_equal(p[~eligible], base[~eligible])
        assert verdicts.accepted.to_numpy()[~low].all()
        for name, q in [('baseline', base), ('map_patch', p)]:
            high = decisions(q).accepted.to_numpy()
            metrics = probability_metrics(prediction_table(rows, q, name))
            correct = (q > .5) == y
            summaries.append(dict(split=split, policy=name, n=len(rows), coverage=1., full_correct=int(correct.sum()),
                full_accuracy=metrics['acc'], full_logloss=metrics['logloss'], full_brier=metrics['brier'],
                baseline_low_n=int(low.sum()), baseline_low_accuracy=correct[low].mean(),
                eligible_n=int(eligible.sum()), high_confidence_n=int(high.sum()),
                high_confidence_accuracy=correct[high].mean(), low_to_high_n=int((low & high).sum()),
                low_to_high_correct=int((low & high & correct).sum())))
        outputs.append(rows[['match_id', 'date', 'split', 'team1', 'team2']].assign(y_true=y,
            baseline_p_team1=base, p_team1=p, baseline_low=low, map_patch_eligible=eligible, supported_maps=support,
            map_elo_edge=edge, predicted_team=np.where(p > .5, 1, 2), confidence=verdicts.confidence,
            confidence_status=np.where(verdicts.accepted, 'high', 'low')))
    for name, expected in hashes.items():
        if csv_checksum(ROOT / name) != expected:
            raise RuntimeError(f'Input changed during evaluation: {name}')
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'summary.csv', index=False)
    pd.concat(outputs, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    (out / 'run.json').write_text(json.dumps(dict(
        protocol='fixed patch, trained only on chronological training OOF; val and historical test are scored only',
        test_status='exploratory: previously inspected historical test, no later labeled matches in snapshot',
        threshold=DEFAULT_THRESHOLD, lookback_days=LOOKBACK_DAYS, min_games_per_team_map=MIN_GAMES_PER_TEAM_MAP,
        min_shared_maps=MIN_SHARED_MAPS, support_shrink=SUPPORT_SHRINK, elo_k=ELO_K,
        elo_half_life_days=ELO_HALF_LIFE_DAYS, ridge=RIDGE, model=model, resamples=BOOTSTRAPS, seed=SEED,
        inputs=hashes, paired_vs_baseline=comparisons), indent=2) + '\n', encoding='utf8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    main(parser.parse_args().out)
