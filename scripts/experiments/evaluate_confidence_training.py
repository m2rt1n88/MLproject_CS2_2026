"""Full-coverage comparison of a 60% probability floor and supervised training alternatives."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from scripts.features.basic_team_features import build_features
from data.cleaning.build_clean_match_dataset import clean, events_for_history
from scripts.features.build_test_features import RAW, check_against_release, load_tiers
from scripts.core.confidence import DEFAULT_THRESHOLD, decisions
from scripts.core.match_splits_and_metrics import (
    EXPECTED_COUNTS, ROOT, chronological_folds, csv_checksum, prediction_table,
    probability_metrics, validate_predictions, verify_snapshot,
)
from scripts.features.roster_and_map_features import past_features
from scripts.features.team_and_opponent_strength import build as build_strength
from scripts.training.train_release_models import DATA, REPORT, design, partition, predict, weights

OUT = ROOT / 'reports/confidence_training'
C = .001
MULTIPLIER = 1.15
SOFT_MARGIN_WEIGHT = .5
HARD_SAMPLE_WEIGHT = 1.5
BOOTSTRAPS = 2000
SEED = 20261201


def floor_confidence(p):
    """Deliberately change the confidence only, not the predicted winner (even at 50%)."""
    p = decisions(p).p_team1.to_numpy()
    low = np.nextafter(1 - DEFAULT_THRESHOLD, 0.)
    return np.where(p > .5, np.maximum(p, DEFAULT_THRESHOLD), np.minimum(p, low))


def objective(beta, x, signs, sample_weight, margin_weight):
    """Binary log loss plus L2 and an optional hinge on the signed true-class score."""
    signed = signs * (x @ beta)
    residual = np.maximum(0., logit(DEFAULT_THRESHOLD) - MULTIPLIER * signed)
    data_loss = np.logaddexp(0., -signed) + margin_weight * residual**2 / 2
    slope = -expit(-signed) - margin_weight * MULTIPLIER * residual
    # Release uses mirrored rows; both give the same data term, so divide the penalty by two.
    alpha = 1 / (2 * C)
    norm = sample_weight.sum()
    loss = (sample_weight @ data_loss + alpha * (beta @ beta) / 2) / norm
    grad = (x.T @ (sample_weight * signs * slope) + alpha * beta) / norm
    return loss, grad


def fit_coefficients(x, labels, sample_weight, margin_weight=0.):
    signs = 2 * np.asarray(labels, dtype=float) - 1
    result = minimize(objective, np.zeros(x.shape[1]), args=(x, signs, sample_weight, margin_weight),
        method='L-BFGS-B', jac=True, options=dict(ftol=1e-14, gtol=1e-9, maxiter=1000))
    if not result.success or np.linalg.norm(result.jac, ord=np.inf) > 1e-6:
        raise RuntimeError(f'Optimizer did not converge: {result.message}')
    return result.x


def training_weights(train):
    """Use only earlier-time predictions to identify difficult training samples."""
    held = pd.concat([train.iloc[j] for _, j in chronological_folds(train)])
    table = pd.read_csv(REPORT / 'logistic_regression_enhanced_oof.csv', float_precision='round_trip')
    aligned = validate_predictions(table, held)
    low = ~decisions(aligned.p_team1).accepted.to_numpy()
    hard = train.match_id.isin(held.match_id[low]).to_numpy()
    original = weights(train)
    weighted = original * np.where(hard, HARD_SAMPLE_WEIGHT, 1.)
    # Preserve aggregate sample weight so regularization strength does not also change.
    weighted *= original.sum() / weighted.sum()
    return original, weighted, int(hard.sum()), len(held)


def build_test_rows():
    verify_snapshot()
    matches, maps, raw_maps, _ = clean(pd.read_csv(RAW / 'cs2_all_tiers_games.csv', low_memory=False), load_tiers())
    features = build_features(matches, maps).merge(
        past_features(matches, maps, events_for_history(raw_maps, matches)), on='match_id', validate='one_to_one',
    ).merge(build_strength(matches, maps), on='match_id', validate='one_to_one')
    if len(features) != len(matches):
        raise ValueError('Rebuilding features lost matches')
    check_against_release(features)
    return features[features.split.eq('test')].reset_index(drop=True)


def paired(p, base, y, dates, mask):
    p, base, y = p[mask], base[mask], y[mask]
    change = ((p > .5) == y).astype(int) - ((base > .5) == y)
    groups = pd.DataFrame(dict(day=dates[mask].dt.normalize(), change=change, n=1)).groupby('day').sum()
    rng = np.random.default_rng(SEED)
    sampled = groups.to_numpy()[rng.integers(len(groups), size=(BOOTSTRAPS, len(groups)))].sum(axis=1)
    return dict(wrong_to_right=int((change == 1).sum()), right_to_wrong=int((change == -1).sum()),
                accuracy_delta=float(change.mean()), accuracy_ci=np.quantile(sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist())


def main(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Use a new output directory: {out}')
    primary = ROOT / 'models/logistic_regression_enhanced/model.joblib'
    paths = [primary, *(REPORT / f'logistic_regression_enhanced_{s}.csv' for s in ('oof', 'val', 'test')),
             *(DATA / f'logistic_regression_enhanced/{s}.csv' for s in ('train', 'val'))]
    checksums = {p.relative_to(ROOT).as_posix(): csv_checksum(p) for p in paths}
    train, val = partition('train'), partition('val').reset_index(drop=True)
    bundle = joblib.load(primary)
    if bundle['train_sha256'] != csv_checksum(paths[-2]) or bundle['multiplier'] != MULTIPLIER or bundle['estimator'].C != C:
        raise ValueError('Unexpected published model or hyperparameters')
    x = bundle['scaler'].transform(design(train).to_numpy())
    w, hard_w, hard_n, oof_n = training_weights(train)
    y = train.team1_won.to_numpy()
    betas = {
        'matched_refit': fit_coefficients(x, y, w),
        'soft_margin_60': fit_coefficients(x, y, w, SOFT_MARGIN_WEIGHT),
        'low_oof_upweight': fit_coefficients(x, y, hard_w),
    }
    test = build_test_rows()
    summary, per_match, changes, deltas = [], [], {}, {}
    for split, rows in [('val', val), ('test', test)]:
        if len(rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'Wrong number of {split} matches')
        saved = pd.read_csv(REPORT / f'logistic_regression_enhanced_{split}.csv', float_precision='round_trip')
        p = validate_predictions(saved, rows).p_team1.to_numpy()
        np.testing.assert_allclose(predict(bundle, rows), p, atol=1e-6, rtol=0)
        x = bundle['scaler'].transform(design(rows).to_numpy())
        q = {name: expit(MULTIPLIER * (x @ beta)) for name, beta in betas.items()}
        deltas[split] = float(np.max(np.abs(q['matched_refit'] - p)))
        np.testing.assert_allclose(q['matched_refit'], p, atol=1e-3, rtol=0)
        y = rows.team1_won.to_numpy()
        low = ~decisions(p).accepted.to_numpy()
        changes[split] = {}
        for name, pred in {'baseline': p, 'hard_floor_60': floor_confidence(p), **q}.items():
            hard = pred > .5
            correct = hard == y
            confident = decisions(pred).accepted.to_numpy()
            if name == 'hard_floor_60':
                np.testing.assert_array_equal(hard, p > .5)
                assert confident.all()
            metrics = probability_metrics(prediction_table(rows, pred, name))
            summary.append(dict(split=split, model=name, n=len(rows), prediction_coverage=1.,
                full_correct=int(correct.sum()), full_accuracy=metrics['acc'], logloss=metrics['logloss'], brier=metrics['brier'],
                baseline_low_n=int(low.sum()), baseline_low_accuracy=float(correct[low].mean()), confident_n=int(confident.sum())))
            changes[split][name] = dict(full=paired(pred, p, y, rows.date, np.ones(len(rows), dtype=bool)),
                                        baseline_low=paired(pred, p, y, rows.date, low))
            per_match.append(rows[['match_id', 'split']].assign(model=name, y_true=y,
                p_team1=pred, predicted_team=np.where(hard, 1, 2), reaches_60=confident))
    if not all(csv_checksum(ROOT / n) == h for n, h in checksums.items()):
        raise RuntimeError('Input changed during evaluation')
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'summary.csv', index=False)
    pd.concat(per_match, ignore_index=True).to_csv(out / 'predictions.csv', index=False)
    (out / 'run.json').write_text(json.dumps(dict(
        protocol='fixed training variants; validation and previously inspected historical test scored only',
        n_train=len(train), n_oof=oof_n, n_upweighted=hard_n, threshold=DEFAULT_THRESHOLD,
        upweight=HARD_SAMPLE_WEIGHT, soft_margin_weight=SOFT_MARGIN_WEIGHT, C=C, multiplier=MULTIPLIER,
        seed=SEED, bootstrap_match_days=BOOTSTRAPS, matched_refit_max_probability_gap=deltas,
        inputs=checksums, paired_vs_baseline=changes), indent=2) + '\n', encoding='utf8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out)
