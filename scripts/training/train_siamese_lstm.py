from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch import nn

from scripts.features.ablation import ece
from scripts.features.basic_team_features import normalize_team
from scripts.core.match_splits_and_metrics import (ROOT, TEST_START, chronological_folds, csv_checksum,
    prediction_table, probability_metrics, validate_predictions)
from scripts.features.sequence_features import (CONTEXT_FEATURES, STEP_FEATURES, TEAM_FEATURES,
    build_sequences, load_matches, positions)
from scripts.training.train_release_models import design, partition, weights

DATA = ROOT / 'data/processed/clean_v2'
MODEL = ROOT / 'models/lstm/selected_training.pt'
REPORT = ROOT / 'reports/neural_models'
NAME = 'siamese_lstm'
SEED = 2026
SEEDS = (2026, 2027, 2028)
# LRS is selected per fold on an inner early-stop split of the fit side (see select_lr).
LRS = (2e-3, 1e-3)
BASE = dict(head=16, dropout=0.2, weight_decay=1e-2, lin_l2=0.02, batch=128,
            max_epochs=100, patience=10, es_frac=0.15, es_gap_days=14)
CANDIDATES = [
    dict(key='seq_n20_h16', label='sequence only, N=20, 16 hidden', n_steps=20, hidden=16, hybrid=False, weighted=False),
    dict(key='seq_n20_h32', label='sequence only, N=20, 32 hidden', n_steps=20, hidden=32, hybrid=False, weighted=False),
    dict(key='seq_n10_h16', label='sequence only, N=10, 16 hidden', n_steps=10, hidden=16, hybrid=False, weighted=False),
    dict(key='hyb_n20_h16', label='hybrid (+ release linear term), N=20, 16 hidden', n_steps=20, hidden=16, hybrid=True, weighted=False),
    dict(key='hyb_n10_h16', label='hybrid (+ release linear term), N=10, 16 hidden', n_steps=10, hidden=16, hybrid=True, weighted=False),
    dict(key='hyb_n20_h16_w', label='hybrid, N=20, 16 hidden, 365-day half-life weights', n_steps=20, hidden=16, hybrid=True, weighted=True),
]


class Siamese(nn.Module):
    """One shared encoder and one shared scoring head; the score is the difference of the two sides, plus an optional antisymmetric linear term."""

    def __init__(self, hidden: int, n_lin: int = 0, head: int = 16, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(len(STEP_FEATURES), hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden + len(TEAM_FEATURES) + len(CONTEXT_FEATURES), head),
                                  nn.Tanh(), nn.Linear(head, 1))
        self.lin = nn.Linear(n_lin, 1, bias=False) if n_lin else None
        if self.lin is not None:
            nn.init.zeros_(self.lin.weight)

    def forward(self, seq, length, team, ctx, x=None):
        b, _, n, f = seq.shape
        out, _ = self.lstm(seq.reshape(b * 2, n, f))
        flat = length.reshape(-1)
        # Left-aligned sequences: take the last valid step, and a zero vector for a side without history.
        h = out[torch.arange(b * 2, device=seq.device), (flat - 1).clamp(min=0)]
        h = h * (flat > 0).unsqueeze(-1).to(h.dtype)
        h = self.drop(h.reshape(b, 2, -1))
        z = self.head(torch.cat([h, team, ctx.unsqueeze(1).expand(-1, 2, -1)], -1)).squeeze(-1)
        s = z[:, 0] - z[:, 1]
        if self.lin is not None:
            s = s + self.lin(x).squeeze(-1)
        return s


def gather(data: dict, pos: np.ndarray, x: np.ndarray | None = None) -> dict:
    out = {k: data[k][pos] for k in ('seq', 'length', 'team', 'ctx')}
    if x is not None:
        out['x'] = np.asarray(x, np.float32)
    return out


def swap(inputs: dict) -> dict:
    """Swap the two sides: reverse the team axis, negate the difference features, keep the symmetric context."""
    out = {k: inputs[k][:, ::-1].copy() for k in ('seq', 'length', 'team')}
    out['ctx'] = inputs['ctx'].copy()
    if 'x' in inputs:
        out['x'] = -inputs['x']
    return out


def to_tensors(inputs: dict, device) -> dict:
    return {k: torch.as_tensor(np.ascontiguousarray(v), device=device) for k, v in inputs.items()}


def make_model(cfg: dict, n_lin: int) -> Siamese:
    return Siamese(cfg['hidden'], n_lin if cfg['hybrid'] else 0,
                   head=cfg.get('head', BASE['head']), dropout=cfg.get('dropout', BASE['dropout']))


def scores(model: Siamese, inputs: dict, batch: int = 4096) -> np.ndarray:
    """Logits in eval mode on CPU, returned as float64 so identical weights give identical results."""
    model = model.cpu().eval()
    t = to_tensors(inputs, 'cpu')
    return _scores(model, t, batch)


def _scores(model: Siamese, t: dict, batch: int = 4096) -> np.ndarray:
    model.eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(t['seq']), batch):
            sl = {k: v[i:i + batch] for k, v in t.items()}
            res.append(model(sl['seq'], sl['length'], sl['team'], sl['ctx'], sl.get('x')).double().cpu().numpy())
    return np.concatenate(res)


def train_one(cfg: dict, inputs: dict, y: np.ndarray, w: np.ndarray, seed: int, device,
              epochs: int | None = None, es: tuple | None = None) -> tuple[dict, int]:
    """Train one seed. With es=(inputs, y) the best epoch is chosen on that early-stop set, otherwise training runs a fixed number of epochs."""
    p = {**BASE, **cfg}
    torch.manual_seed(seed)
    n_lin = inputs['x'].shape[1] if 'x' in inputs else 0
    model = make_model(p, n_lin).to(device)
    lin = [q for name, q in model.named_parameters() if name.startswith('lin.')]
    rest = [q for name, q in model.named_parameters() if not name.startswith('lin.')]
    groups = [dict(params=rest, weight_decay=p['weight_decay'])] + ([dict(params=lin, weight_decay=0.0)] if lin else [])
    opt = torch.optim.AdamW(groups, lr=p['lr'])
    t = to_tensors(inputs, device)
    es_t = to_tensors(es[0], device) if es is not None else None
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    wt = torch.as_tensor(w / w.mean(), dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    total = epochs if es is None else p['max_epochs']
    best = (np.inf, 0, None)
    for epoch in range(1, total + 1):
        model.train()
        for idx in torch.randperm(n, generator=gen).split(p['batch']):
            idx = idx.to(device)
            s = model(t['seq'][idx], t['length'][idx], t['team'][idx], t['ctx'][idx],
                      t['x'][idx] if 'x' in t else None)
            loss = (nn.functional.binary_cross_entropy_with_logits(s, yt[idx], reduction='none') * wt[idx]).mean()
            if lin:
                loss = loss + p['lin_l2'] * lin[0].pow(2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if es is not None:
            # Early stopping only picks the epoch count and may run on the training device; final probabilities are recomputed on CPU.
            ll = logloss(expit(_scores(model, es_t)), es[1])
            if ll < best[0] - 1e-5:
                best = (ll, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            elif epoch - best[1] >= p['patience']:
                break
    if es is not None:
        return best[2], best[1], best[0]          # (state, best epoch, best early-stop log loss)
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, total


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_states(cfg: dict, states: list[dict], n_lin: int) -> list[Siamese]:
    models = []
    for state in states:
        model = make_model({**BASE, **cfg}, n_lin)
        model.load_state_dict(state)
        models.append(model.eval())
    return models


def ensemble(models: list[Siamese], inputs: dict) -> np.ndarray:
    return np.mean([expit(scores(m, inputs)) for m in models], axis=0)


def x_scale(x: np.ndarray) -> np.ndarray:
    """Divide by the root mean square without centring, preserving the antisymmetry x -> -x (as the release design does)."""
    s = np.sqrt(np.mean(np.asarray(x, float) ** 2, axis=0))
    return np.where(s > 1e-8, s, 1.0)


def es_split(rows: pd.DataFrame, frac: float, gap_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Early-stop split inside the fit side: the most recent frac of match days is held out, the inner training set ends gap_days before it."""
    days = rows.date.dt.normalize()
    unique = np.sort(days.unique())
    start = pd.Timestamp(unique[-max(1, int(round(len(unique) * frac)))])
    inner = np.flatnonzero(rows.date < start - pd.Timedelta(days=gap_days))
    held = np.flatnonzero(days >= start)
    if not len(inner) or not len(held):
        raise ValueError('Empty early-stopping partition')
    return inner, held


def prepare(cfg: dict, data: dict, rows: pd.DataFrame, x: np.ndarray | None):
    """Model inputs for `rows`; the hybrid scaling uses only those rows' own features, never labels."""
    p = {**BASE, **cfg}
    scale = x_scale(x) if p['hybrid'] else None
    inputs = gather(data, positions(data, rows.match_id), x / scale if p['hybrid'] else None)
    return inputs, scale


def select_lr(cfg: dict, data: dict, rows: pd.DataFrame, x: np.ndarray | None, device,
              seeds=SEEDS, lrs=LRS) -> dict:
    """Select the learning rate and epoch counts using only an inner early-stop split of `rows`."""
    p = {**BASE, **cfg}
    inputs, _ = prepare(cfg, data, rows, x)
    y = rows.team1_won.to_numpy(float)
    inner, held = es_split(rows, p['es_frac'], p['es_gap_days'])
    sub = lambda d, idx: {k: v[idx] for k, v in d.items()}
    # Inner weights are recomputed from the latest inner date.
    wi = weights(rows.iloc[inner]) if p['weighted'] else np.ones(len(inner))
    per_lr = {}
    for lr in lrs:
        epochs, losses = [], []
        for seed in seeds:
            _, e, ll = train_one(dict(cfg, lr=lr), sub(inputs, inner), y[inner], wi, seed, device,
                                 es=(sub(inputs, held), y[held]))
            epochs.append(max(int(e), 1))
            losses.append(float(ll))
        per_lr[str(lr)] = dict(epochs=epochs, inner_logloss=losses, mean_logloss=float(np.mean(losses)))
    best = min(lrs, key=lambda lr: (per_lr[str(lr)]['mean_logloss'], lrs.index(lr)))
    return dict(lr=float(best), epochs=per_lr[str(best)]['epochs'], per_lr=per_lr,
                n_inner=int(len(inner)), n_es=int(len(held)))


def fit_side(cfg: dict, data: dict, rows: pd.DataFrame, x: np.ndarray | None, device,
             seeds=SEEDS, epochs: int | None = None, lr: float | None = None) -> dict:
    """Train three seeds on a set of matches in their original orientation."""
    p = {**BASE, **cfg}
    selection = None
    if epochs is None:
        selection = select_lr(cfg, data, rows, x, device, seeds=seeds)
        lr, per_seed = selection['lr'], selection['epochs']
    else:
        if lr is None:
            raise ValueError('A fixed-epoch fit needs a fixed learning rate')
        per_seed = [int(epochs)] * len(seeds)
    inputs, scale = prepare(cfg, data, rows, x)
    y = rows.team1_won.to_numpy(float)
    w = weights(rows) if p['weighted'] else np.ones(len(rows))
    states = []
    for seed, e in zip(seeds, per_seed):
        state, _ = train_one(dict(cfg, lr=lr), inputs, y, w, seed, device, epochs=e)
        states.append(state)
    return dict(states=states, epochs=[int(e) for e in per_seed], lr=float(lr), selection=selection,
                x_scale=None if scale is None else scale.tolist())


def final_choice(fold_fits: list[dict], lrs=LRS) -> tuple[float, int]:
    """Release model: majority rate over the outer folds (ties take the earlier entry in lrs) and the
    rounded median of that rate's inner early-stop epochs across folds and seeds."""
    votes = [f['lr'] for f in fold_fits]
    lr = max(lrs, key=lambda v: (votes.count(v), -lrs.index(v)))
    epochs = [e for f in fold_fits for e in f['selection']['per_lr'][str(lr)]['epochs']]
    return float(lr), int(round(np.median(epochs)))


def outer_oof(cfg: dict, data: dict, train: pd.DataFrame, x: np.ndarray, columns: list[str], folds, device,
              log=print) -> tuple[np.ndarray, list[dict]]:
    """Outer chronological OOF loop; each fold fits on train.iloc[i] only and predicts the held-out fold."""
    oof = np.full(len(train), np.nan)
    fits = []
    for f, (i, j) in enumerate(folds):
        fitted = fit_side(cfg, data, train.iloc[i], x[i], device)
        bundle = bundle_for(cfg, fitted, columns, data['elo_k'])
        oof[j] = predict_with(bundle, data, train.iloc[j])
        fits.append(dict(lr=fitted['lr'], epochs=fitted['epochs'], selection=fitted['selection']))
        log(f'  {cfg["key"]:<14} fold {f + 1} lr {fitted["lr"]:g} epochs {fitted["epochs"]} '
            f'inner ll ' + ' / '.join(f'{k}:{v["mean_logloss"]:.4f}' for k, v in fitted['selection']['per_lr'].items()))
    return oof, fits


def model_inputs(bundle: dict, data: dict, rows: pd.DataFrame) -> dict:
    pos = positions(data, rows.match_id)
    if not (np.array_equal(data['team1'][pos], rows.team1.map(normalize_team).to_numpy())
            and np.array_equal(data['team2'][pos], rows.team2.map(normalize_team).to_numpy())):
        raise ValueError('Team orientation differs between rows and the match history')
    x = None
    if bundle['hybrid']:
        d = design(rows)
        if list(d) != bundle['columns']:
            raise ValueError('Enhanced logistic regression feature order has changed')
        x = d.to_numpy(float) / np.asarray(bundle['x_scale'])
    return gather(data, pos, x)


def predict_with(bundle: dict, data: dict, rows: pd.DataFrame) -> np.ndarray:
    models = load_states(bundle['config'], bundle['states'], len(bundle['columns']) if bundle['hybrid'] else 0)
    return ensemble(models, model_inputs(bundle, data, rows))


def predict(bundle: dict, matches_all: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """Score `rows` (clean_v2 pre-match feature rows in their original orientation) and return p_team1 in input order."""
    data = build_sequences(matches_all, bundle['n_steps'], bundle['elo_k'])
    if data['elo_k'] != bundle['elo_k']:
        raise ValueError('Elo K differs from training')
    return predict_with(bundle, data, rows)


def bundle_for(cfg: dict, fitted: dict, columns: list[str], k: float) -> dict:
    return dict(stage=NAME, config={kk: cfg[kk] for kk in ('key', 'label', 'n_steps', 'hidden', 'hybrid', 'weighted')},
                hybrid=bool(cfg['hybrid']), n_steps=int(cfg['n_steps']), elo_k=float(k),
                columns=list(columns), **fitted)


def summary(p: np.ndarray, y: np.ndarray) -> dict:
    table = pd.DataFrame({'match_id': np.arange(len(y)), 'y_true': y, 'p_team1': p, 'model': NAME})
    return dict(n=len(y), **probability_metrics(table), ece=ece(p, y))


def day_bootstrap(p: np.ndarray, ref: np.ndarray, y: np.ndarray, dates: pd.Series,
                  reps: int = 2000, seed: int = SEED) -> tuple[float, tuple[float, float]]:
    """Paired bootstrap of the per-match log-loss difference (this model minus the release model), resampling whole days; interval at the 2.5 and 97.5 percentiles."""
    def loss(q):
        q = np.clip(q, 1e-15, 1 - 1e-15)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q))

    d = loss(p) - loss(ref)
    by_day = pd.DataFrame({'day': pd.to_datetime(dates).dt.normalize().to_numpy(), 'd': d}).groupby('day').d
    sums, counts = by_day.sum().to_numpy(), by_day.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(sums), size=(reps, len(sums)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    return float(d.mean()), (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def setup(device_name: str | None = None):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    return torch.device(device_name or ('cuda' if torch.cuda.is_available() else 'cpu'))


def history_source() -> pd.DataFrame:
    """Training and verification read only matches before the test period, so test labels never enter memory."""
    m = load_matches()
    return m[m.date < TEST_START].reset_index(drop=True)


def save(bundle: dict) -> None:
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, MODEL)


def load_bundle() -> dict:
    return torch.load(MODEL, map_location='cpu', weights_only=True)


def main(device_name: str | None = None):
    t0 = time.time()
    device = setup(device_name)
    pre = history_source()
    train, val = partition('train'), partition('val')
    x_train, x_val = design(train), design(val)
    columns = list(x_train)
    xt = x_train.to_numpy(float)
    y = train.team1_won.to_numpy()
    folds = list(chronological_folds(train))
    order = np.concatenate([j for _, j in folds])
    held = train.iloc[order].reset_index(drop=True)
    k = None
    data = {}
    for n in sorted({c['n_steps'] for c in CANDIDATES}):
        data[n] = build_sequences(pre, n)
        k = data[n]['elo_k']
    print(f'device {device}  train {len(train):,}  val {len(val):,}  OOF {len(order):,}  Elo K={k}', flush=True)

    cand_rows, oof_by_key = [], {}
    for cfg in CANDIDATES:
        # Held-out log loss is pooled into OOF only after every fold of this configuration is done, and never feeds back into rate or epoch selection.
        oof, fits = outer_oof(cfg, data[cfg['n_steps']], train, xt, columns, folds, device,
                              log=lambda s: print(f'{s}  ({time.time() - t0:.0f}s)', flush=True))
        final_lr, final_epochs = final_choice(fits)
        m = summary(oof[order], y[order])
        oof_by_key[cfg['key']] = oof
        cand_rows.append(dict(cfg, oof=m, fold_lr=[f['lr'] for f in fits],
                              fold_epochs=[e for f in fits for e in f['epochs']],
                              fold_selection=[f['selection'] for f in fits],
                              final_lr=final_lr, final_epochs=final_epochs))
        print(f'  {cfg["key"]:<14} OOF acc={m["acc"]:.4f} ll={m["logloss"]:.4f} ece={m["ece"]:.4f} '
              f'fold lr={[f["lr"] for f in fits]} -> final lr={final_lr:g}, epochs={final_epochs}', flush=True)

    best = min(cand_rows, key=lambda r: (r['oof']['logloss'], -r['oof']['acc']))
    print(f'\nselected {best["key"]}: {best["label"]}, release model lr={best["final_lr"]:g}, '
          f'{best["final_epochs"]} epochs', flush=True)
    cfg = next(c for c in CANDIDATES if c['key'] == best['key'])
    fitted = fit_side(cfg, data[cfg['n_steps']], train, xt, device,
                      epochs=best['final_epochs'], lr=best['final_lr'])
    bundle = bundle_for(cfg, fitted, columns, k)
    bundle.update(dataset='v9-clean-v2', train_sha256=csv_checksum(DATA / 'logistic_regression_enhanced/train.csv'),
                  base=dict(BASE), lrs=list(LRS), seeds=list(SEEDS))
    save(bundle)
    val_pred = predict(load_bundle(), pre, val)
    train_seconds = time.time() - t0

    oof_held = oof_by_key[best['key']][order]
    metrics = {'oof': summary(oof_held, held.team1_won.to_numpy()),
               'val': summary(val_pred, val.team1_won.to_numpy())}
    refs = {}
    for split, rows in (('oof', held), ('val', val)):
        ref = pd.read_csv(ROOT / 'reports/release' / f'logistic_regression_enhanced_{split}.csv')
        refs[split] = ref.set_index('match_id').loc[rows.match_id].p_team1.to_numpy()
        metrics['logistic_regression_enhanced_' + split] = summary(refs[split], rows.team1_won.to_numpy())
    REPORT.mkdir(parents=True, exist_ok=True)
    for split, rows, p in (('oof', held, oof_held), ('val', val, val_pred)):
        prediction_table(rows, p, NAME).to_csv(REPORT / f'lstm_{split}.csv', index=False)
        validate_predictions(pd.read_csv(REPORT / f'lstm_{split}.csv'), rows)
    for split, rows, p in (('oof', held, oof_held), ('val', val, val_pred)):
        d, ci = day_bootstrap(p, refs[split], rows.team1_won.to_numpy(), rows.date)
        metrics[f'vs_logistic_regression_enhanced_{split}'] = dict(d_logloss=d, lo=ci[0], hi=ci[1], resample='match_day', reps=2000, seed=SEED)
    metrics['candidates'] = [dict(key=r['key'], label=r['label'], n_steps=r['n_steps'], hidden=r['hidden'],
                                  hybrid=r['hybrid'], weighted=r['weighted'], oof=r['oof'],
                                  fold_lr=r['fold_lr'], fold_epochs=r['fold_epochs'],
                                  fold_selection=r['fold_selection'],
                                  final_lr=r['final_lr'], final_epochs=r['final_epochs']) for r in cand_rows]
    metrics['selected'] = dict(bundle['config'], fold_lr=best['fold_lr'], final_lr=best['final_lr'],
                               final_epochs=best['final_epochs'], seeds=list(SEEDS))
    metrics['training'] = dict(device=str(device), seconds=round(train_seconds, 1), base=dict(BASE),
                               lrs=list(LRS), elo_k=k, torch=torch.__version__,
                               lr_rule='per (config, outer fold): lowest mean inner early-stop log loss over 3 seeds '
                                       '(tie -> earlier in lrs); final: majority of the 5 fold choices, epochs = '
                                       'median of that lr\'s inner early-stop epochs over folds x seeds')
    (REPORT / 'lstm_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf8')
    write_report(len(held), cand_rows, best, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != 'candidates'}, indent=2))


def verify():
    setup('cpu')
    val = partition('val')
    metrics = json.loads((REPORT / 'lstm_metrics.json').read_text(encoding='utf8'))
    bundle = load_bundle()
    if bundle['train_sha256'] != csv_checksum(DATA / 'logistic_regression_enhanced/train.csv') or bundle['stage'] != NAME:
        raise ValueError('LSTM bundle is not trained on the current clean_v2 snapshot')
    if bundle['config']['key'] != metrics['selected']['key'] or bundle['lr'] != metrics['selected']['final_lr']:
        raise ValueError('Saved weights differ from the selected configuration')
    t = validate_predictions(pd.read_csv(REPORT / 'lstm_val.csv'), val)
    if not t.model.eq(NAME).all() or metrics['val']['n'] != len(val):
        raise ValueError('Unexpected LSTM validation predictions')
    p = predict(bundle, history_source(), val)
    np.testing.assert_allclose(p, t.p_team1, rtol=0, atol=1e-6)
    fresh = summary(p, val.team1_won.to_numpy())
    for key in ('acc', 'logloss', 'brier', 'ece'):
        np.testing.assert_allclose(fresh[key], metrics['val'][key], rtol=0, atol=1e-6)
    for k, v in probability_metrics(t).items():
        np.testing.assert_allclose(v, metrics['val'][k], rtol=0, atol=1e-12)
    print(f'Siamese LSTM verified: {len(val)} val matches recomputed from saved weights '
          f'(max |dp| = {np.abs(p - t.p_team1.to_numpy()).max():.2e}).')


def write_report(n_held, cand_rows, best, metrics):
    mv, sel = metrics['val'], metrics['selected']
    v, o = metrics['vs_logistic_regression_enhanced_val'], metrics['vs_logistic_regression_enhanced_oof']
    md = ['# Neural models and fusion (2/2): Siamese LSTM', '',
          f'selected: {sel["label"]}; lr {sel["final_lr"]:g}, {sel["final_epochs"]} epochs, '
          f'seeds {", ".join(str(s) for s in sel["seeds"])}; OOF {n_held:,} rows', '',
          '## Candidates (OOF)', '',
          '| configuration | N | hidden | hybrid | weighted | fold lr | OOF acc | OOF log loss | OOF ECE | final lr | epochs |',
          '|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|']
    for r in cand_rows:
        star = ' **selected**' if r['key'] == best['key'] else ''
        md.append(f'| {r["label"]}{star} | {r["n_steps"]} | {r["hidden"]} | {"yes" if r["hybrid"] else "no"} | '
                  f'{"yes" if r["weighted"] else "no"} | {" / ".join(f"{x:g}" for x in r["fold_lr"])} | '
                  f'{r["oof"]["acc"]:.2%} | {r["oof"]["logloss"]:.4f} | {r["oof"]["ece"]:.4f} | '
                  f'{r["final_lr"]:g} | {r["final_epochs"]} |')
    md += ['', '## Per-match comparison', '',
           '| scope | n | acc | log loss | Brier | ECE |', '|---|---:|---:|---:|---:|---:|']
    for label, key in (('release model OOF', 'logistic_regression_enhanced_oof'), ('LSTM OOF', 'oof'),
                       ('release model val', 'logistic_regression_enhanced_val'), ('**LSTM val**', 'val')):
        r = metrics[key]
        md.append(f'| {label} | {r["n"]:,} | {r["acc"]:.2%} | {r["logloss"]:.4f} | {r["brier"]:.4f} | {r["ece"]:.4f} |')
    md += ['', '## Paired bootstrap vs release model (match days, 2,000 draws)', '',
           '| split | delta log loss | 95% CI |', '|---|---|---|',
           f'| val | {v["d_logloss"]:+.5f} | [{v["lo"]:+.5f}, {v["hi"]:+.5f}] |',
           f'| OOF | {o["d_logloss"]:+.5f} | [{o["lo"]:+.5f}, {o["hi"]:+.5f}] |', '',
           '## Reproduction', '', '```bat',
           '.venv\\\\neural_models\\\\Scripts\\\\python.exe -B -m scripts.training.train_siamese_lstm train',
           '.venv\\\\neural_models\\\\Scripts\\\\python.exe -B -m scripts.training.train_siamese_lstm verify', '```', '']
    (REPORT / 'LSTM.md').parent.mkdir(parents=True, exist_ok=True)
    (REPORT / 'LSTM.md').write_text('\n'.join(md) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Siamese LSTM scoring each side from its own recent match history.')
    parser.add_argument('action', choices=['train', 'verify'])
    parser.add_argument('--device', default=None, help='cuda or cpu; defaults to GPU when available')
    args = parser.parse_args()
    main(args.device) if args.action == 'train' else verify()
