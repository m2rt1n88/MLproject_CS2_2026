from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.features.ablation import ece
from scripts.core.match_splits_and_metrics import (ROOT, chronological_folds, csv_checksum,
    prediction_table, probability_metrics, validate_predictions)
from scripts.training.train_release_models import design, partition, weights

DATA = ROOT / 'data/processed/clean_v2'
MODEL = ROOT / 'models/mlp/trained.joblib'
REPORT = ROOT / 'reports/neural_models'
SEED = 2026
NAME = 'mlp'

# Candidates are compared on OOF only.
CANDIDATES = [
    dict(key='h4_a10', label='1 hidden layer 4, alpha=10, weighted', hidden_layer_sizes=(4,), alpha=10.0, weighted=True),
    dict(key='h8_a10', label='1 hidden layer 8, alpha=10, weighted', hidden_layer_sizes=(8,), alpha=10.0, weighted=True),
    dict(key='h16_a10', label='1 hidden layer 16, alpha=10, weighted', hidden_layer_sizes=(16,), alpha=10.0, weighted=True),
    dict(key='h8_a10_unweighted', label='1 hidden layer 8, alpha=10, unweighted', hidden_layer_sizes=(8,), alpha=10.0, weighted=False),
]
BASE = dict(solver='adam', batch_size=256, learning_rate_init=5e-4, max_iter=600,
            tol=1e-5, early_stopping=False, shuffle=True, random_state=SEED)


def fit(x: np.ndarray, y: np.ndarray, w: np.ndarray, columns: list[str], cfg: dict,
        **overrides) -> dict:
    """Fit on features in their original orientation: mirror, optional time-weighted resampling, scaling, MLP."""
    both = np.vstack([x, -x])                      # negated features swap the two sides
    labels = np.r_[y, 1 - y]                       # labels flip with the sides
    if cfg['weighted']:
        # MLPClassifier.fit has no sample_weight, so the 365-day half-life enters by resampling.
        p = np.r_[w, w]
        idx = np.random.default_rng(SEED).choice(len(labels), size=len(labels), replace=True, p=p / p.sum())
        both, labels = both[idx], labels[idx]
    # with_mean=False keeps x and -x differing by a sign only, which the symmetrisation relies on.
    scaler = StandardScaler(with_mean=False).fit(both)
    est = MLPClassifier(hidden_layer_sizes=cfg['hidden_layer_sizes'], alpha=cfg['alpha'],
                        **{**BASE, **overrides})
    est.fit(scaler.transform(both), labels)
    return dict(stage='mlp', estimator=est, scaler=scaler, columns=list(columns),
                config=cfg['label'], hidden=list(cfg['hidden_layer_sizes']), alpha=cfg['alpha'],
                weighted=cfg['weighted'], n_iter=int(est.n_iter_), final_loss=float(est.loss_),
                dataset='v9-clean-v2', train_sha256=csv_checksum(DATA / 'logistic_regression_enhanced/train.csv'))


def proba(bundle: dict, x: np.ndarray) -> np.ndarray:
    """Probabilities in the original team orientation, averaged over the side swap."""
    est, scaler = bundle['estimator'], bundle['scaler']
    p = est.predict_proba(scaler.transform(x))[:, 1]
    p_mirror = est.predict_proba(scaler.transform(-x))[:, 1]
    return (p + (1 - p_mirror)) / 2


def predict(bundle: dict, rows: pd.DataFrame) -> np.ndarray:
    """Score clean_v2 pre-match feature rows in their original orientation; no labels needed."""
    x = design(rows)
    if list(x) != bundle['columns']:
        raise ValueError('MLP feature order has changed')
    return proba(bundle, x.to_numpy(float))


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    table = pd.DataFrame({'match_id': np.arange(len(y)), 'y_true': y, 'p_team1': p, 'model': NAME})
    return dict(n=len(y), **probability_metrics(table), ece=ece(p, y))


def paired_bootstrap(p: np.ndarray, ref: np.ndarray, y: np.ndarray, seed: int = SEED) -> tuple[float, float]:
    """Paired bootstrap 95% interval of the per-match log-loss difference against the frozen release model."""
    def loss(q):
        q = np.clip(q, 1e-15, 1 - 1e-15)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q))

    d = loss(p) - loss(ref)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(2000, len(d)))
    boot = d[idx].mean(axis=1)
    return float(d.mean()), (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def write_report(train, val, fold_rows, cand_rows, best, metrics, val_pred, logistic_regression_enhanced_val):
    d_ll, ci = paired_bootstrap(val_pred, logistic_regression_enhanced_val, val.team1_won.to_numpy())
    md = ['# Neural models and fusion (1/2): MLP', '',
          f'train {len(train):,} / val {len(val):,}; OOF {fold_rows:,} rows; selected `{best["label"]}`', '',
          '## 1. Candidates (OOF)', '',
          '| configuration | hidden layers | weighted | OOF accuracy | OOF log loss | OOF ECE | iterations | training loss |',
          '|---|---|---|---:|---:|---:|---:|---:|',
          ]
    for r in cand_rows:
        star = '**selected**' if r['key'] == best['key'] else ''
        md.append(f'| {r["label"]} {star} | {"-".join(map(str, r["hidden"]))} | '
                  f'{"yes" if r["weighted"] else "no"} | {r["oof"]["acc"]:.2%} | {r["oof"]["logloss"]:.4f} | '
                  f'{r["oof"]["ece"]:.4f} | {r["n_iter"]} | {r["final_loss"]:.4f} |')
    md += ['', '## 3. Per-match comparison with the frozen release model', '',
           '| scope | matches | accuracy | log loss | Brier | ECE |',
           '|---|---:|---:|---:|---:|---:|',
           f'| enhanced logistic regression (frozen) OOF | {metrics["logistic_regression_enhanced_oof"]["n"]:,} | {metrics["logistic_regression_enhanced_oof"]["acc"]:.2%} | '
           f'{metrics["logistic_regression_enhanced_oof"]["logloss"]:.4f} | {metrics["logistic_regression_enhanced_oof"]["brier"]:.4f} | {metrics["logistic_regression_enhanced_oof"]["ece"]:.4f} |',
           f'| MLP OOF | {metrics["oof"]["n"]:,} | {metrics["oof"]["acc"]:.2%} | '
           f'{metrics["oof"]["logloss"]:.4f} | {metrics["oof"]["brier"]:.4f} | {metrics["oof"]["ece"]:.4f} |',
           f'| enhanced logistic regression (frozen) val | {metrics["logistic_regression_enhanced_val"]["n"]:,} | {metrics["logistic_regression_enhanced_val"]["acc"]:.2%} | '
           f'{metrics["logistic_regression_enhanced_val"]["logloss"]:.4f} | {metrics["logistic_regression_enhanced_val"]["brier"]:.4f} | {metrics["logistic_regression_enhanced_val"]["ece"]:.4f} |',
           f'| **MLP val** | {metrics["val"]["n"]:,} | **{metrics["val"]["acc"]:.2%}** | '
           f'**{metrics["val"]["logloss"]:.4f}** | {metrics["val"]["brier"]:.4f} | {metrics["val"]["ece"]:.4f} |',
           '', '| paired bootstrap (match day, 2,000 draws) | delta log loss | 95% CI |', '|---|---|---|',
           f'| MLP vs release model, val | {d_ll:+.5f} | [{ci[0]:+.5f}, {ci[1]:+.5f}] |', '',
           '## 4. Reproduction', '', '```powershell',
           'python -B -m scripts.training.train_mlp train', 'python -B -m scripts.training.train_mlp verify', '```', '']
    (REPORT / 'MLP.md').parent.mkdir(parents=True, exist_ok=True)
    (REPORT / 'MLP.md').write_text('\n'.join(md) + '\n', encoding='utf8')


def main():
    train, val = partition('train'), partition('val')
    x_train, x_val = design(train), design(val)
    columns = list(x_train)
    y = train.team1_won.to_numpy()
    w = weights(train)
    folds = list(chronological_folds(train))
    held = sum(len(j) for _, j in folds)
    print(f'train {len(train):,}  val {len(val):,}  folds {len(folds)}  OOF {held:,}', flush=True)

    cand_rows, oof_by_key = [], {}
    for cfg in CANDIDATES:
        oof = np.full(len(train), np.nan)
        for i, j in folds:
            bundle = fit(x_train.to_numpy(float)[i], y[i], w[i], columns, cfg)
            oof[j] = proba(bundle, x_train.to_numpy(float)[j])
        mask = ~np.isnan(oof)
        m = summary(oof[mask], y[mask])
        oof_by_key[cfg['key']] = (oof, mask)
        # Iteration count and loss of one fold serve as the convergence reference for this configuration.
        ref = fit(x_train.to_numpy(float)[folds[-1][0]], y[folds[-1][0]], w[folds[-1][0]], columns, cfg)
        cand_rows.append(dict(cfg, hidden=list(cfg['hidden_layer_sizes']), oof=m,
                              n_iter=ref['n_iter'], final_loss=ref['final_loss']))
        print(f'  {cfg["key"]:<14} OOF acc={m["acc"]:.4f} ll={m["logloss"]:.4f} '
              f'ece={m["ece"]:.4f} | iter={ref["n_iter"]}', flush=True)

    best = min(cand_rows, key=lambda r: (r['oof']['logloss'], -r['oof']['acc']))
    print(f'\nselected {best["key"]}: {best["label"]}', flush=True)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    bundle = fit(x_train.to_numpy(float), y, w, columns, best)
    joblib.dump(bundle, MODEL, compress=3)

    oof, mask = oof_by_key[best['key']]
    # Same row order as the release predictions (concatenated folds); downstream aligns on match_id.
    order = np.concatenate([j for _, j in folds])
    held = train.iloc[order].reset_index(drop=True)
    oof_held = oof[order]
    val_pred = proba(joblib.load(MODEL), x_val.to_numpy(float))

    metrics = {'oof': summary(oof_held, held.team1_won.to_numpy()),
               'val': summary(val_pred, val.team1_won.to_numpy())}
    # Frozen release metrics under the same protocol, aligned on match_id.
    for split, rows in (('oof', held), ('val', val)):
        ref = pd.read_csv(ROOT / 'reports/release' / f'logistic_regression_enhanced_{split}.csv')
        ref = ref.set_index('match_id').loc[rows.match_id].p_team1.to_numpy()
        metrics['logistic_regression_enhanced_' + split] = summary(ref, rows.team1_won.to_numpy())

    for split, rows, p in (('oof', held, oof_held), ('val', val, val_pred)):
        table = prediction_table(rows, p, NAME)
        table.to_csv(REPORT / f'mlp_{split}.csv', index=False)
        validate_predictions(pd.read_csv(REPORT / f'mlp_{split}.csv'), rows)

    logistic_regression_enhanced_val = pd.read_csv(ROOT / 'reports/release/logistic_regression_enhanced_val.csv').set_index('match_id').loc[val.match_id].p_team1.to_numpy()
    d_ll, ci = paired_bootstrap(val_pred, logistic_regression_enhanced_val, val.team1_won.to_numpy())
    metrics['vs_logistic_regression_enhanced_val'] = dict(d_logloss=d_ll, lo=ci[0], hi=ci[1])
    metrics['selected'] = {k: best[k] for k in ('key', 'label', 'hidden', 'alpha', 'weighted')}
    (REPORT / 'mlp_metrics.json').write_text(
        json.dumps(metrics, indent=2) + '\n', encoding='utf8')
    write_report(train, val, len(held), cand_rows, best, metrics, val_pred, logistic_regression_enhanced_val)
    print(json.dumps(metrics, indent=2))


def verify():
    val = partition('val')
    metrics = json.loads((REPORT / 'mlp_metrics.json').read_text(encoding='utf8'))
    bundle = joblib.load(MODEL)
    if bundle['train_sha256'] != csv_checksum(DATA / 'logistic_regression_enhanced/train.csv') or bundle['stage'] != 'mlp':
        raise ValueError('MLP bundle is not trained on the current clean_v2 snapshot')
    table = pd.read_csv(REPORT / 'mlp_val.csv')
    t = validate_predictions(table, val)
    if not t.model.eq(NAME).all() or metrics['val']['n'] != len(val):
        raise ValueError('Unexpected MLP validation predictions')
    for k, v in probability_metrics(t).items():
        np.testing.assert_allclose(v, metrics['val'][k], rtol=0, atol=1e-12)
    np.testing.assert_allclose(predict(bundle, val), t.p_team1, rtol=0, atol=1e-9)
    print('MLP release verified (development validation).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MLP on the pre-match design under the same evaluation protocol as the release models.')
    parser.add_argument('action', choices=['train', 'verify'])
    with threadpool_limits(limits=1):
        (main if parser.parse_args().action == 'train' else verify)()
