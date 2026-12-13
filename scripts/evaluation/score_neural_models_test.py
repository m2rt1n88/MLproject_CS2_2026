from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.training import stack_models
from scripts.training import train_siamese_lstm as lstm
from scripts.features.ablation import ece
from scripts.features.basic_team_features import build_features
from data.cleaning.build_clean_match_dataset import clean, events_for_history
from scripts.features.build_test_features import RAW, check_against_release, load_tiers
from scripts.core.match_splits_and_metrics import (ROOT, TEST_START, csv_checksum, prediction_table,
    probability_metrics, validate_predictions, verify_snapshot)
from scripts.features.roster_and_map_features import past_features
from scripts.features.sequence_features import load_matches
from scripts.features.team_and_opponent_strength import build as build_strength

REPORT = ROOT / 'reports/neural_models'
LOGISTIC_REGRESSION_ENHANCED_TEST = ROOT / 'reports/release/logistic_regression_enhanced_test.csv'
OUT = {'lstm': REPORT / 'lstm_test.csv', 'stack': REPORT / 'stacking_test.csv'}
MANIFEST = REPORT / 'test_manifest.json'
METRICS = REPORT / 'test_metrics.json'
N_TEST = 2159
THRESHOLDS = (0.55, 0.60, 0.65, 0.70)


def file_sha(path) -> str:
    return csv_checksum(path)


def test_rows() -> pd.DataFrame:
    """Same as build_test_features: rebuild all features online, then slice out the test period."""
    verify_snapshot()
    m, maps, raw_maps, _ = clean(pd.read_csv(RAW / 'cs2_all_tiers_games.csv', low_memory=False), load_tiers())
    p0 = build_features(m, maps)
    p1 = past_features(m, maps, events_for_history(raw_maps, m))
    extra = build_strength(m, maps)
    features = (p0.merge(p1, on='match_id', validate='one_to_one')
                  .merge(extra, on='match_id', validate='one_to_one'))
    if len(features) != len(m):
        raise SystemExit('Feature rows do not match the number of matches')
    check_against_release(features)
    test = features[features.split.eq('test')].reset_index(drop=True)
    if len(test) != N_TEST or test.date.min() < TEST_START:
        raise SystemExit(f'Test split must hold {N_TEST} matches after {TEST_START.date()}, got {len(test)}')
    return test


def check_logistic_regression_enhanced(test: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Recompute release test probabilities and match the published file, proving the rebuild is faithful."""
    import joblib
    from scripts.training.train_release_models import predict as logistic_regression_enhanced_predict
    bundle = joblib.load(ROOT / 'models/logistic_regression_enhanced/model.joblib')
    p = logistic_regression_enhanced_predict(bundle, test)
    released = validate_predictions(pd.read_csv(LOGISTIC_REGRESSION_ENHANCED_TEST), test).p_team1.to_numpy(float)
    gap = float(np.max(np.abs(p - released)))
    # 1e-6 tolerance: the published file came from another numpy build; fusion uses the published values.
    if gap > 1e-6:
        raise SystemExit(f'Rebuilt release probabilities differ from the published test predictions (max |dp| = {gap:.3g})')
    return released, gap


def flip_day(matches: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Truncate at `day` inclusive and flip every result on that day."""
    out = matches[matches.date.dt.normalize() <= day].copy()
    today = out.date.dt.normalize().eq(day)
    out.loc[today, 'team1_won'] = 1 - out.loc[today, 'team1_won']
    out.loc[today, ['score1', 'score2']] = out.loc[today, ['score2', 'score1']].to_numpy()
    return out


def leak_checks(bundle: dict, matches: pd.DataFrame, test: pd.DataFrame, p: np.ndarray, n: int = 6) -> list[dict]:
    """Sample test days: drop later matches and flip that day's results; LSTM predictions must not move."""
    days = np.sort(test.date.dt.normalize().unique())
    picks = [pd.Timestamp(days[i]) for i in np.linspace(0, len(days) - 1, n).round().astype(int)]
    out = []
    for day in picks:
        mask = test.date.dt.normalize().eq(day).to_numpy()
        q = lstm.predict(bundle, flip_day(matches, day), test[mask])
        gap = float(np.max(np.abs(q - p[mask])))
        out.append(dict(day=str(day.date()), n=int(mask.sum()), max_abs_diff=gap))
        print(f'  leak check {day.date()}  {mask.sum():>3} matches  max |dp| = {gap:.3g}', flush=True)
        if gap > 1e-12:
            raise SystemExit(f'{day.date()}: LSTM predictions change after truncating and flipping that day, so history leaks')
    return out


def bytes_sha(path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict() -> None:
    lock = json.loads(stack_models.LOCK.read_text(encoding='utf8'))
    stack_models.verify_inputs(lock)                      # OOF/val inputs still match the locked versions
    recipe = lock['primary']
    if set(recipe['models']) != {'lstm', 'logistic_regression_enhanced'}:
        raise SystemExit(f'Locked recipe is not release model + LSTM: {recipe["models"]}')
    print(f'locked recipe {recipe["name"]}  weights {recipe["weights"]}', flush=True)

    print('Rebuilding test-period features (same as build_test_features)...', flush=True)
    with threadpool_limits(limits=1):
        test = test_rows()
    logistic_regression_enhanced_p, logistic_regression_enhanced_gap = check_logistic_regression_enhanced(test)
    print(f'  release recomputation matches the published file: max |dp| = {logistic_regression_enhanced_gap:.3g}', flush=True)

    lstm.setup('cpu')
    bundle = lstm.load_bundle()
    matches = load_matches()                          # all matches: history updates day by day inside the test period
    lstm_p = lstm.predict(bundle, matches, test)
    checks = leak_checks(bundle, matches, test, lstm_p)
    stack_p = stack_models.apply(lock, {'logistic_regression_enhanced': logistic_regression_enhanced_p, 'lstm': lstm_p})
    swap = stack_models.apply(lock, {'logistic_regression_enhanced': 1 - logistic_regression_enhanced_p, 'lstm': 1 - lstm_p})
    if not np.allclose(stack_p + swap, 1, atol=1e-12):
        raise SystemExit('Fused predictions are not complementary after swapping sides')

    for key, name, p in (('lstm', lstm.NAME, lstm_p), ('stack', stack_models.NAME, stack_p)):
        prediction_table(test, p, name).to_csv(OUT[key], index=False)
        validate_predictions(pd.read_csv(OUT[key]), test)
    MANIFEST.write_text(json.dumps(dict(
        source='v9-clean-v2', n_test=int(len(test)),
        date_range=[str(test.date.min()), str(test.date.max())],
        stacking_lock_sha256=file_sha(stack_models.LOCK), lstm_model_sha256=bytes_sha(lstm.MODEL),
        recipe=recipe, logistic_regression_enhanced_rebuild_max_abs_diff=logistic_regression_enhanced_gap, leak_checks=checks,
        outputs={str(p.relative_to(ROOT)).replace('\\', '/'): file_sha(p) for p in OUT.values()},
        note='Test-period features are rebuilt online from all matches; the LSTM only uses earlier match days. No test metric is computed at this stage.',
    ), indent=2) + '\n', encoding='utf8')
    print(f'wrote {", ".join(p.name for p in OUT.values())} and {MANIFEST.name}; no test metric computed yet', flush=True)


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    t = pd.DataFrame({'y_true': y, 'p_team1': p})
    return dict(n=int(len(y)), correct=int(((p > .5) == y).sum()), **probability_metrics(t), ece=ece(p, y))


def selective(p: np.ndarray, y: np.ndarray) -> list[dict]:
    conf = np.maximum(p, 1 - p)
    rows = []
    for t in THRESHOLDS:
        keep = conf >= t
        acc = float(((p[keep] > .5) == y[keep]).mean()) if keep.any() else float('nan')
        rows.append(dict(threshold=t, n=int(keep.sum()), coverage=float(keep.mean()), acc=acc))
    return rows


def evaluate(force: bool = False) -> None:
    if METRICS.exists() and not force:
        raise SystemExit('The test split was already scored (test_metrics.json exists); rescoring needs --force and is recorded in the report.')
    manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
    if manifest['stacking_lock_sha256'] != file_sha(stack_models.LOCK) or manifest['lstm_model_sha256'] != bytes_sha(lstm.MODEL):
        raise SystemExit('The locked recipe or the LSTM weights changed after predict')
    for rel, sha in manifest['outputs'].items():
        if file_sha(ROOT / rel) != sha:
            raise SystemExit(f'Prediction file changed after predict: {rel}')
    info = pd.read_csv(ROOT / 'reports/release/test_features.csv', parse_dates=['date'])
    if len(info) != N_TEST or not info.match_id.is_unique:
        raise SystemExit('test_features.csv has an unexpected row count')
    info['team1_won'] = info.team1_won.astype(int)
    preds = {'logistic_regression_enhanced': validate_predictions(pd.read_csv(LOGISTIC_REGRESSION_ENHANCED_TEST), info).p_team1.to_numpy(float),
             'lstm': validate_predictions(pd.read_csv(OUT['lstm']), info).p_team1.to_numpy(float),
             'stack': validate_predictions(pd.read_csv(OUT['stack']), info).p_team1.to_numpy(float)}
    y = info.team1_won.to_numpy(float)
    tier = np.select([info.tier1.eq(1), info.tier2.eq(1), info.tier3.eq(1)], ['tier1', 'tier2', 'tier3'], 'unknown')
    out = dict(n=int(len(y)), recipe=manifest['recipe'], forced_rerun=bool(force), models={})
    for name, p in preds.items():
        r = dict(all=summary(p, y), selective=selective(p, y),
                 tiers={t: summary(p[tier == t], y[tier == t]) for t in ('tier1', 'tier2', 'tier3') if (tier == t).any()})
        if name != 'logistic_regression_enhanced':
            d = stack_models.loss_vector(y, p) - stack_models.loss_vector(y, preds['logistic_regression_enhanced'])
            mean, lo, hi = stack_models.day_bootstrap(d, info.date)
            r['vs_logistic_regression_enhanced'] = dict(d_logloss=mean, lo=lo, hi=hi, resample='match_day', reps=stack_models.BOOT_REPS,
                              seed=stack_models.SEED, extra_correct=int(r['all']['correct'] - summary(preds['logistic_regression_enhanced'], y)['correct']))
        out['models'][name] = r
    METRICS.write_text(json.dumps(out, indent=2) + '\n', encoding='utf8')
    for name, r in out['models'].items():
        a = r['all']
        extra = f"  delta={r['vs_logistic_regression_enhanced']['d_logloss']:+.5f} [{r['vs_logistic_regression_enhanced']['lo']:+.5f}, {r['vs_logistic_regression_enhanced']['hi']:+.5f}]" if 'vs_logistic_regression_enhanced' in r else ''
        print(f"  {name:<6} acc={a['acc']:.4f} ({a['correct']}/{a['n']}) ll={a['logloss']:.5f} "
              f"brier={a['brier']:.5f} ece={a['ece']:.4f}{extra}", flush=True)
    print(f'wrote {METRICS.name}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Final test scoring for the neural models and fusion; evaluated once.')
    parser.add_argument('action', choices=['predict', 'evaluate'])
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if args.action == 'predict':
        predict()
    else:
        evaluate(args.force)
