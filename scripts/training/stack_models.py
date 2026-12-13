from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.core.match_splits_and_metrics import (ROOT, chronological_folds, csv_checksum,
    prediction_table, probability_metrics, validate_predictions)
from scripts.training.train_release_models import partition

REPORT = ROOT / 'reports/neural_models'
LOCK = REPORT / 'stacking_selection.json'
SEED = 2026
GAP_DAYS = 30
BOOT_REPS = 2000
EPS = 1e-12
NAME = 'neural_models_stack'
INCUMBENT = 'logistic_regression_enhanced'
DEFAULT_BASES = ['random_forest_31', 'mlp', 'lstm']
KINDS = ('mean', 'convex', 'logit')
FILES = {
    'random_forest_31': 'reports/release/random_forest_31_{split}.csv',
    'logistic_regression_enhanced': 'reports/release/logistic_regression_enhanced_{split}.csv',
    'mlp': 'reports/neural_models/mlp_{split}.csv',
    'lstm': 'reports/neural_models/lstm_{split}.csv',
}
CONTROLS = [dict(name='logistic_regression_enhanced', kind='identity', models=['logistic_regression_enhanced']),
            dict(name='scaled_logistic_regression_enhanced', kind='logit', models=['logistic_regression_enhanced'])]


# ---------------------------------------------------------------- meta-learners

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_convex(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum log loss of p @ w subject to w >= 0 and sum(w) = 1."""
    k = p.shape[1]

    def objective(w):
        q = np.clip(p @ w, EPS, 1 - EPS)
        loss = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        return float(loss), p.T @ ((q - y) / (q * (1 - q))) / len(y)

    res = minimize(objective, np.full(k, 1 / k), jac=True, method='SLSQP', bounds=[(0., 1.)] * k,
                   constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1, 'jac': lambda w: np.ones(k)}],
                   options={'ftol': 1e-14, 'maxiter': 500})
    if not res.success:
        raise ValueError(f'Convex weights did not converge: {res.message}')
    w = np.clip(res.x, 0., None)
    return w / w.sum()


def fit_logit(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum log loss of expit(logit(p) @ w) with w >= 0 and no intercept."""
    z = logit(p)
    k = z.shape[1]

    def objective(w):
        s = z @ w
        return float(np.mean(np.logaddexp(0., s) - y * s)), z.T @ (expit(s) - y) / len(y)

    res = minimize(objective, np.full(k, 1 / k), jac=True, method='L-BFGS-B', bounds=[(0., 20.)] * k,
                   options={'gtol': 1e-10, 'ftol': 1e-14, 'maxiter': 1000})
    if not res.success:
        raise ValueError(f'Logit stack did not converge: {res.message}')
    return res.x


def fit_weights(kind: str, p: np.ndarray, y: np.ndarray) -> list[float]:
    if kind == 'identity':
        return [1.0]
    if kind == 'mean':
        return [1.0 / p.shape[1]] * p.shape[1]
    if kind == 'convex':
        return fit_convex(p, y).tolist()
    if kind == 'logit':
        return fit_logit(p, y).tolist()
    raise ValueError(f'Unknown meta-learner: {kind}')


def combine(kind: str, weights, p: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if kind == 'identity':
        return p[:, 0]
    if kind in ('mean', 'convex'):
        return p @ w
    if kind == 'logit':
        return expit(logit(p) @ w)
    raise ValueError(f'Unknown meta-learner: {kind}')


def fit_spec(spec: dict, probs: dict, y: np.ndarray, mask: np.ndarray) -> dict:
    p = np.column_stack([probs[m][mask] for m in spec['models']])
    return dict(name=spec['name'], kind=spec['kind'], models=list(spec['models']),
                weights=fit_weights(spec['kind'], p, y[mask]))


def apply_recipe(recipe: dict, probs_by_model: dict) -> np.ndarray:
    cols = [np.asarray(probs_by_model[m], dtype=float) for m in recipe['models']]
    if len({c.shape for c in cols}) != 1 or cols[0].ndim != 1:
        raise ValueError('Each model needs one probability per match, same length')
    return combine(recipe['kind'], recipe['weights'], np.column_stack(cols))


def apply(selection: dict, probs_by_model: dict[str, np.ndarray]) -> np.ndarray:
    """Apply the locked recipe; `selection` is the lock file content or a bare recipe."""
    recipe = selection['primary'] if 'primary' in selection else selection
    return apply_recipe(recipe, probs_by_model)


# ---------------------------------------------------------------- inputs and folds

def input_files(models: list[str]) -> dict[str, str]:
    """{relative path: tag} of every OOF and val prediction file needed by the given models."""
    return {FILES[m].format(split=s): f'{m}_{s}' for m in models for s in ('oof', 'val')}


def available_models(requested: list[str]) -> tuple[list[str], list[str]]:
    unknown = [b for b in requested if b not in FILES or b == INCUMBENT]
    if unknown:
        raise ValueError(f'Unsupported base models: {unknown}')
    present = [b for b in requested if all((ROOT / p).is_file() for p in input_files([b]))]
    return present, [b for b in requested if b not in present]


def read_predictions(m: str, split: str, rows: pd.DataFrame) -> np.ndarray:
    """Read one base model's predictions and align them to the match_id order of `rows`."""
    table = pd.read_csv(ROOT / FILES[m].format(split=split))
    return validate_predictions(table, rows).p_team1.to_numpy(float)


def load_selection_context(models: list[str]) -> dict:
    """Training-period OOF rows in concatenated fold order. Selection never touches val."""
    train = partition('train')
    folds = list(chronological_folds(train))
    order = np.concatenate([j for _, j in folds])
    fold = np.concatenate([np.full(len(j), k + 1) for k, (_, j) in enumerate(folds)])
    held = train.iloc[order].reset_index(drop=True)
    return dict(held=held, fold=fold, y=held.team1_won.to_numpy(float),
                oof={m: read_predictions(m, 'oof', held) for m in models})


def load_validation_context(models: list[str]) -> dict:
    """Development validation rows, labels and base-model predictions; used by validate only."""
    val = partition('val')
    return dict(val=val, y_val=val.team1_won.to_numpy(float),
                val_p={m: read_predictions(m, 'val', val) for m in models})


def forward_fit_mask(dates, fold_ids: np.ndarray, k: int, gap_days: int = GAP_DAYS) -> np.ndarray:
    """Rows that may fit fold k: earlier folds only, and at least gap_days before its first day."""
    dates = pd.Series(pd.to_datetime(np.asarray(dates)))
    fold_ids = np.asarray(fold_ids)
    start = dates[fold_ids == k].min().normalize()
    cutoff = start - pd.Timedelta(gap_days, unit='D')
    return (fold_ids < k) & (dates < cutoff).to_numpy()


def candidate_specs(bases: list[str]) -> list[dict]:
    specs = [dict(name=f'{INCUMBENT}+{x}/{kind}', kind=kind, models=[INCUMBENT, x])
             for x in bases for kind in KINDS]
    if len(bases) >= 2:
        specs.append(dict(name=f'{INCUMBENT}+all/logit', kind='logit', models=[INCUMBENT, *bases]))
    return specs


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = probability_metrics(pd.DataFrame({'y_true': y, 'p_team1': p}))
    return dict(n=int(len(y)), **out)


def forward_predictions(spec: dict, ctx: dict) -> tuple[np.ndarray, dict]:
    pred = np.full(len(ctx['y']), np.nan)
    weights = {}
    for k in range(2, 6):
        fit_mask = forward_fit_mask(ctx['held'].date, ctx['fold'], k)
        recipe = fit_spec(spec, ctx['oof'], ctx['y'], fit_mask)
        test = ctx['fold'] == k
        pred[test] = apply_recipe(recipe, {m: ctx['oof'][m][test] for m in spec['models']})
        weights[str(k)] = dict(weights=recipe['weights'], n_fit=int(fit_mask.sum()))
    return pred, weights


def score_forward(ctx: dict, pred: np.ndarray) -> dict:
    out = {str(k): metrics(ctx['y'][ctx['fold'] == k], pred[ctx['fold'] == k]) for k in range(2, 6)}
    scored = ctx['fold'] >= 2
    out['pooled'] = metrics(ctx['y'][scored], pred[scored])
    return out


def sha_inputs(models: list[str]) -> dict[str, str]:
    return {rel: csv_checksum(ROOT / rel) for rel in input_files(models)}


def verify_inputs(lock: dict) -> None:
    for rel, sha in lock['inputs'].items():
        path = ROOT / rel
        if not path.is_file() or csv_checksum(path) != sha:
            raise ValueError(f'Input changed since selection was locked: {rel}. '
                             'Re-run `select --force` (this redoes selection) instead of validating.')


# ---------------------------------------------------------------- select

def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def select(requested: list[str], force: bool = False) -> dict:
    if (REPORT / 'stacking_val.csv').exists() and not force:
        raise SystemExit('stacking_val.csv exists: val was already scored with a previous lock. '
                         'Re-selecting changes the pre-registered set; pass --force to redo it.')
    bases, missing = available_models(requested)
    models = [INCUMBENT, *bases]
    print(f'bases present: {bases}  missing: {missing}', flush=True)
    ctx = load_selection_context(models)
    inputs = sha_inputs(models)
    specs = candidate_specs(bases)

    results, preds = {}, {}
    for role, group in (('control', CONTROLS), ('candidate', specs)):
        for spec in group:
            pred, fold_weights = forward_predictions(spec, ctx)
            preds[spec['name']] = pred
            results[spec['name']] = dict(name=spec['name'], role=role, kind=spec['kind'],
                                         models=spec['models'], folds=score_forward(ctx, pred),
                                         fold_weights=fold_weights)
    ref_logistic_regression_enhanced, ref_scaled = results['logistic_regression_enhanced']['folds'], results['scaled_logistic_regression_enhanced']['folds']
    passing = []
    for r in results.values():
        f = r['folds']
        r['wins_vs_logistic_regression_enhanced'] = sum(f[str(k)]['logloss'] < ref_logistic_regression_enhanced[str(k)]['logloss'] for k in range(2, 6))
        r['wins_vs_scaled_logistic_regression_enhanced'] = sum(f[str(k)]['logloss'] < ref_scaled[str(k)]['logloss'] for k in range(2, 6))
        r['passes'] = bool(r['role'] == 'candidate'
                           and f['pooled']['logloss'] < ref_logistic_regression_enhanced['pooled']['logloss']
                           and f['pooled']['logloss'] < ref_scaled['pooled']['logloss']
                           and r['wins_vs_logistic_regression_enhanced'] >= 3 and r['wins_vs_scaled_logistic_regression_enhanced'] >= 3)
        if r['passes']:
            passing.append(r)
    if passing:
        best = min(passing, key=lambda r: r['folds']['pooled']['logloss'])
        spec = next(s for s in specs if s['name'] == best['name'])
        reason = 'lowest pooled forward log loss among candidates passing the gate'
    else:
        spec = CONTROLS[0]
        reason = 'no candidate passed the gate; fusion did not beat the release model, so primary is the release model itself'
    primary = fit_spec(spec, ctx['oof'], ctx['y'], np.ones(len(ctx['y']), dtype=bool))
    lock = dict(
        version=1, seed=SEED, gap_days=GAP_DAYS,
        gate='pooled forward logloss below both the release model and its logit-scaled control, and lower in >=3 of 4 folds against each',
        bases_requested=requested, bases_present=bases, bases_missing=missing, models=models,
        inputs=inputs, candidates=list(results.values()), primary=primary, primary_reason=reason)
    lock = jsonable(lock)

    REPORT.mkdir(parents=True, exist_ok=True)
    rows, table = [], []
    for r in results.values():
        for fold, m in r['folds'].items():
            base = ref_logistic_regression_enhanced[fold]['logloss']
            rows.append(dict(name=r['name'], role=r['role'], kind=r['kind'], fold=fold, **m,
                             d_logloss_vs_logistic_regression_enhanced=m['logloss'] - base,
                             d_logloss_vs_scaled_logistic_regression_enhanced=m['logloss'] - ref_scaled[fold]['logloss']))
        scored = ctx['fold'] >= 2
        table.append(pd.DataFrame({'match_id': ctx['held'].match_id[scored].to_numpy(),
                                   'y_true': ctx['held'].team1_won[scored].to_numpy(),
                                   'p_team1': preds[r['name']][scored], 'model': r['name']}))
    pd.DataFrame(rows).to_csv(REPORT / 'stacking_forward_metrics.csv', index=False)
    pd.concat(table, ignore_index=True).to_csv(REPORT / 'stacking_forward_predictions.csv', index=False)
    LOCK.write_text(json.dumps(lock, indent=2) + '\n', encoding='utf8')

    for r in lock['candidates']:
        p = r['folds']['pooled']
        print(f'  {r["name"]:<22} {r["role"]:<9} ll={p["logloss"]:.5f} acc={p["acc"]:.4f} '
              f'wins logistic_regression_enhanced/scaled={r["wins_vs_logistic_regression_enhanced"]}/{r["wins_vs_scaled_logistic_regression_enhanced"]} pass={r["passes"]}', flush=True)
    print(f'primary: {primary["name"]}  ({reason})', flush=True)
    return lock


# ---------------------------------------------------------------- validate

def loss_vector(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def day_bootstrap(diff: np.ndarray, days, reps: int = BOOT_REPS, seed: int = SEED):
    """Mean per-match loss difference and its 95% CI, resampling whole match days."""
    codes, _ = pd.factorize(pd.Series(pd.to_datetime(np.asarray(days))).dt.normalize())
    n_days = codes.max() + 1
    sums = np.bincount(codes, weights=diff, minlength=n_days)
    counts = np.bincount(codes, minlength=n_days).astype(float)
    idx = np.random.default_rng(seed).integers(0, n_days, size=(reps, n_days))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def validate() -> dict:
    lock = json.loads(LOCK.read_text(encoding='utf8'))
    verify_inputs(lock)
    models = lock['models']
    ctx = {**load_selection_context(models), **load_validation_context(models)}
    everyone = np.ones(len(ctx['y']), dtype=bool)
    primary_name = lock['primary']['name']
    days = ctx['val'].date.dt.normalize().to_numpy()
    y = ctx['y_val']

    rows, preds = [], {}
    for c in lock['candidates']:
        recipe = fit_spec(c, ctx['oof'], ctx['y'], everyone)
        preds[c['name']] = apply_recipe(recipe, ctx['val_p'])
        rows.append(dict(name=c['name'], role='control' if c['role'] == 'control' else 'diagnostic',
                         kind=c['kind'], models='+'.join(c['models']), weights=recipe['weights']))
        if c['name'] == primary_name:
            np.testing.assert_allclose(recipe['weights'], lock['primary']['weights'], rtol=0, atol=1e-9)
    for m in models:
        if m != INCUMBENT:
            preds[m] = ctx['val_p'][m]
            rows.append(dict(name=m, role='base-diagnostic', kind='single', models=m, weights=[1.0]))
    for r in rows:
        if r['name'] == primary_name:
            r['role'] = 'primary'
    base_loss = loss_vector(y, preds[INCUMBENT])
    for r in rows:
        p = preds[r['name']]
        r.update(metrics(y, p))
        r['d_logloss_vs_logistic_regression_enhanced'], r['ci_lo'], r['ci_hi'] = day_bootstrap(loss_vector(y, p) - base_loss, days)

    final = apply(lock, ctx['val_p'])
    np.testing.assert_allclose(final, preds[primary_name], atol=1e-12)
    table = prediction_table(ctx['val'], final, NAME)
    table.to_csv(REPORT / 'stacking_val.csv', index=False)
    validate_predictions(pd.read_csv(REPORT / 'stacking_val.csv'), ctx['val'])

    out = pd.DataFrame(rows)
    out['weights'] = out['weights'].map(lambda w: ';'.join(f'{v:.6f}' for v in w))
    out.to_csv(REPORT / 'stacking_val_metrics.csv', index=False)
    summary = jsonable(dict(
        primary=lock['primary'], primary_reason=lock['primary_reason'], bases_present=lock['bases_present'],
        bases_missing=lock['bases_missing'], inputs=lock['inputs'],
        forward={c['name']: c['folds']['pooled'] for c in lock['candidates']},
        val={r['name']: {k: r[k] for k in ('role', 'n', 'acc', 'logloss', 'brier', 'd_logloss_vs_logistic_regression_enhanced',
                                           'ci_lo', 'ci_hi')} for r in rows},
        bootstrap=dict(unit='match day', reps=BOOT_REPS, seed=SEED)))
    (REPORT / 'stacking_metrics.json').write_text(
        json.dumps(summary, indent=2) + '\n', encoding='utf8')
    write_report(lock, rows)
    for r in rows:
        print(f'  {r["name"]:<22} {r["role"]:<16} acc={r["acc"]:.4f} ll={r["logloss"]:.5f} '
              f'd={r["d_logloss_vs_logistic_regression_enhanced"]:+.5f} [{r["ci_lo"]:+.5f}, {r["ci_hi"]:+.5f}]', flush=True)
    return summary


# ---------------------------------------------------------------- report

def fmt_w(w) -> str:
    return ' / '.join(f'{v:.3f}' for v in w)


def write_report(lock: dict, rows: list[dict]) -> None:
    """Write the stacking report: forward screen, validation, fitted weights, reproduction commands."""
    primary = lock['primary']
    cands = lock['candidates']
    md = ['# Neural models and fusion: stacking', '',
          '## Forward screen', '',
          '| candidate | fold 2 | fold 3 | fold 4 | fold 5 | pooled acc | pooled log loss | pooled Brier | wins vs release | wins vs scaled | passes |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for c in cands:
        f = c['folds']
        mark = '**' if c['name'] == primary['name'] else ''
        md.append(f'| {mark}{c["name"]}{mark} | ' + ' | '.join(f'{f[str(k)]["logloss"]:.4f}' for k in range(2, 6))
                  + f' | {f["pooled"]["acc"]:.2%} | {f["pooled"]["logloss"]:.5f} | {f["pooled"]["brier"]:.5f}'
                  + (f' | {c["wins_vs_logistic_regression_enhanced"]} | {c["wins_vs_scaled_logistic_regression_enhanced"]} | {"yes" if c["passes"] else "no"} |'
                     if c['role'] == 'candidate' else ' | - | - | control |'))
    md += ['', '## Validation', '',
           '| model | role | acc | log loss | Brier | delta log loss | 95% CI |', '|---|---|---:|---:|---:|---:|---|']
    tag = {'primary': 'primary', 'control': 'control', 'diagnostic': 'diagnostic', 'base-diagnostic': 'single model (diagnostic)'}
    for r in rows:
        mk = '**' if r['role'] == 'primary' else ''
        md.append(f'| {mk}{r["name"]}{mk} | {mk}{tag[r["role"]]}{mk} | {mk}{r["acc"]:.2%}{mk} | '
                  f'{mk}{r["logloss"]:.5f}{mk} | {r["brier"]:.5f} | {r["d_logloss_vs_logistic_regression_enhanced"]:+.5f} | '
                  f'[{r["ci_lo"]:+.5f}, {r["ci_hi"]:+.5f}] |')
    md += ['', '## Fitted weights', '', '| recipe | models | weights |', '|---|---|---|']
    for r in rows:
        if r['role'] != 'base-diagnostic':
            md.append(f'| {r["name"]} | {r["models"]} | {fmt_w(r["weights"])} |')
    md += ['', f'## Forward weights of the primary recipe ({primary["name"]})', '',
           '| fold | rows fitted | weights |', '|---:|---:|---|']
    fw = next(c for c in cands if c['name'] == primary['name'])['fold_weights']
    for k in range(2, 6):
        md.append(f'| {k} | {fw[str(k)]["n_fit"]:,} | {fmt_w(fw[str(k)]["weights"])} |')
    md += ['', '## Reproduction', '', '```powershell',
           'python -B -m scripts.training.stack_models select --bases random_forest_31,mlp,lstm',
           'python -B -m scripts.training.stack_models validate',
           'python -B -m unittest tests.test_stack_models -v', '```', '']
    (REPORT / 'STACKING.md').parent.mkdir(parents=True, exist_ok=True)
    (REPORT / 'STACKING.md').write_text('\n'.join(md), encoding='utf8')


# ---------------------------------------------------------------- CLI

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fusion layer combining base-model probabilities under the same evaluation protocol.', formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['select', 'validate'])
    parser.add_argument('--bases', default=','.join(DEFAULT_BASES), help='comma separated base models other than the release model')
    parser.add_argument('--force', action='store_true', help='re-select even if val was scored before')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.action == 'select':
            select([b for b in args.bases.split(',') if b], args.force)
        else:
            validate()
