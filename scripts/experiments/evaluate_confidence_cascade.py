"""Evaluate fixed 60% fallback policies on saved, chronological CS2 predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.core.confidence import DEFAULT_THRESHOLD, decisions, summarize
from scripts.core.match_splits_and_metrics import (
    EXPECTED_COUNTS, PREDICTION_COLUMNS, ROOT, csv_checksum, split_matches, validate_predictions,
)

PRIMARY = 'logistic_regression_enhanced'
FUSION = 'logistic_regression_enhanced_lstm_mean'
MODELS = (PRIMARY, 'lstm', FUSION)
MATCHES = ROOT / 'data/processed/clean_v2/matches.csv'
SAVED = ROOT / 'reports/lstm_confidence/predictions.csv'
OUT = ROOT / 'reports/confidence_cascade'
BOOTSTRAPS = 2000
SEED = 20261201


def cascade(primary, fallback, threshold=DEFAULT_THRESHOLD):
    """Use fallback only when the primary abstains; apply the same gate to the result."""
    passed = decisions(primary, threshold).accepted.to_numpy()
    second = decisions(fallback, threshold).p_team1.to_numpy()
    if second.shape != passed.shape:
        raise ValueError('Primary and fallback must cover the same matches')
    return np.where(passed, primary, second), ~passed


def paired_deltas(p, baseline, labels, dates, mask):
    """Compare against the primary on exactly the same matches, resampling match days."""
    p, baseline, y = p[mask], baseline[mask], labels[mask]
    if not len(y):
        raise ValueError('Cannot compare an empty subset')
    now, before = (p > .5) == y, (baseline > .5) == y

    def losses(q):
        q = np.clip(q, 1e-15, 1 - 1e-15)
        return -np.where(y == 1, np.log(q), np.log1p(-q))

    delta = np.column_stack((now.astype(int) - before, losses(p) - losses(baseline)))
    daily = pd.DataFrame(delta, columns=['accuracy', 'logloss']).assign(
        day=pd.DatetimeIndex(np.asarray(dates)[mask]).normalize(), n=1,
    ).groupby('day').sum().to_numpy()
    rng = np.random.default_rng(SEED)
    totals = daily[rng.integers(len(daily), size=(BOOTSTRAPS, len(daily)))].sum(axis=1)
    intervals = np.quantile(totals[:, :2] / totals[:, 2, None], [.025, .975], axis=0)
    return dict(n=len(y), wrong_to_right=int((now & ~before).sum()),
                right_to_wrong=int((before & ~now).sum()),
                delta_accuracy=float(delta[:, 0].mean()), accuracy_ci=intervals[:, 0].tolist(),
                delta_logloss=float(delta[:, 1].mean()), logloss_ci=intervals[:, 1].tolist())


def evaluate(matches, probabilities):
    primary, lstm, fusion = (probabilities[name] for name in MODELS)
    lr_lstm, routed = cascade(primary, lstm)
    lr_fusion, _ = cascade(primary, fusion)
    y = matches.team1_won.to_numpy()
    all_rows = np.ones(len(matches), dtype=bool)
    ids = matches.match_id.to_numpy()
    top_n = len(matches) // 2
    summary, comparisons = [], {}
    for name, p in (*probabilities.items(), ('cascade_lstm', lr_lstm), ('cascade_fusion', lr_fusion)):
        info = decisions(p)
        accepted = info.accepted.to_numpy()
        rescued = accepted & routed
        correct = (p > .5) == y
        fixed = np.lexsort((ids, -info.confidence.to_numpy()))[:top_n]
        stats = summarize(p, y)
        summary.append(dict(policy=name, n=len(y), full_accuracy=stats['full']['accuracy'],
                            full_logloss=stats['full']['logloss'], primary_low_n=int(routed.sum()),
                            primary_low_accuracy=correct[routed].mean() if routed.any() else None,
                            selected_n=int(accepted.sum()), coverage=stats['coverage'],
                            selected_accuracy=stats['selected']['accuracy'],
                            top_half_accuracy=correct[fixed].mean(),
                            accepted_primary_low_n=int(rescued.sum()),
                            accepted_primary_low_accuracy=correct[rescued].mean() if rescued.any() else None))
        if name != PRIMARY:
            comparisons[name] = dict(full=paired_deltas(p, primary, y, matches.date, all_rows),
                                     primary_low=paired_deltas(p, primary, y, matches.date, routed))
    return summary, comparisons


def main(out):
    summary_path, run_path = out / 'summary.csv', out / 'run.json'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new output directory: {out}')
    matches = pd.read_csv(MATCHES, usecols=['match_id', 'date', 'team1_won', 'split'])
    chrono = split_matches(matches)
    if not np.array_equal(matches.set_index('match_id').loc[chrono.match_id, 'split'], chrono.split):
        raise ValueError('Saved split differs from the chronological protocol')
    saved = pd.read_csv(SAVED, usecols=[*PREDICTION_COLUMNS, 'split'], float_precision='round_trip')
    if set(saved.split) != {'val', 'test'} or set(saved.model) != set(MODELS):
        raise ValueError('Unexpected saved splits or models')
    summary, comparisons = [], {}
    for split in ('val', 'test'):
        rows = chrono.loc[chrono.split.eq(split)]
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'Unexpected match count for {split}')
        probabilities = {
            name: validate_predictions(
                saved.loc[saved.split.eq(split) & saved.model.eq(name), PREDICTION_COLUMNS], rows,
            ).p_team1.to_numpy() for name in MODELS
        }
        np.testing.assert_allclose(probabilities[FUSION], (probabilities[PRIMARY] + probabilities['lstm']) / 2,
                                   rtol=0, atol=1e-12)
        metrics, comparisons[split] = evaluate(rows, probabilities)
        summary.extend(dict(split=split, **row) for row in metrics)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summary)
    table.to_csv(summary_path, index=False)
    run_path.write_text(json.dumps(dict(threshold=DEFAULT_THRESHOLD, resamples=BOOTSTRAPS, seed=SEED,
        test_status='exploratory: historical test already inspected',
        inputs={p.relative_to(ROOT).as_posix(): csv_checksum(p) for p in (MATCHES, SAVED)},
        paired_vs_primary=comparisons), indent=2) + '\n', encoding='utf8')
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    main(parser.parse_args().out)
