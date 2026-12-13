import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from scripts.training import train_siamese_lstm as lstm
from scripts.core.confidence import decisions, summarize, accuracy_interval
from scripts.core.match_splits_and_metrics import ROOT, csv_checksum, validate_predictions
from scripts.evaluation.score_neural_models_test import test_rows, check_logistic_regression_enhanced, flip_day
from scripts.features.sequence_features import build_sequences, load_matches
from scripts.training.stack_models import apply_recipe
from scripts.training.train_release_models import design, partition, verify


def verify_history_isolation(bundle, history, rows, full_predictions):
    """Compare exact inputs and equal-sized batches, allowing only batch rounding."""
    full = build_sequences(history, bundle['n_steps'], bundle['elo_k'])
    days = np.sort(rows.date.dt.normalize().unique())
    result = []
    for index in np.linspace(0, len(days)-1, 6).round().astype(int):
        day = pd.Timestamp(days[index])
        mask = rows.date.dt.normalize().eq(day).to_numpy()
        subset = rows.loc[mask]
        altered = build_sequences(flip_day(history, day), bundle['n_steps'], bundle['elo_k'])
        a, b = lstm.model_inputs(bundle, full, subset), lstm.model_inputs(bundle, altered, subset)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f'{day}: {key} changed')
        p = lstm.predict_with(bundle, full, subset)
        q = lstm.predict_with(bundle, altered, subset)
        np.testing.assert_array_equal(p, q)
        gap = float(np.max(np.abs(p-full_predictions[mask])))
        np.testing.assert_allclose(p, full_predictions[mask], atol=1e-6, rtol=0)
        result.append(dict(day=str(day.date()), n=int(mask.sum()), inputs_identical=True,
                           same_batch_prediction_difference=0., full_batch_rounding_difference=gap))
        print(f'History isolation {day.date()}: exact inputs and predictions match; batch rounding {gap:.3g}', flush=True)
    return result


def main(out, model_out=None):
    out = Path(out)
    model_out = Path(model_out) if model_out is not None else ROOT/'models/lstm/runs'/out.name/'model.pt'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}')
    if model_out.exists():
        raise FileExistsError(f'Model already exists: {model_out}')
    out.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    protected = [p for folder in ('data', 'reports/release', 'reports/neural_models', 'models/random_forest_31', 'models/logistic_regression_enhanced')
                 for p in (ROOT / folder).rglob('*') if p.is_file()]
    before = {str(p.relative_to(ROOT)): csv_checksum(p) for p in protected}
    historical = json.loads((lstm.REPORT / 'lstm_metrics.json').read_text(encoding='utf8'))
    selected = historical['selected']
    cfg = next(c for c in lstm.CANDIDATES if c['key'] == selected['key'])
    assert all(cfg[k] == selected[k] for k in cfg)
    assert historical['training']['base'] == lstm.BASE
    recipe = json.loads((lstm.REPORT / 'test_manifest.json').read_text(encoding='utf8'))['recipe']
    assert recipe == dict(name='logistic_regression_enhanced+lstm/mean', kind='mean', models=['logistic_regression_enhanced', 'lstm'], weights=[.5, .5])
    device = lstm.setup('cpu')
    verify()
    train, val = partition('train'), partition('val')
    pre = lstm.history_source()
    data = build_sequences(pre, cfg['n_steps'], historical['training']['elo_k'])
    x = design(train)
    print(f'Locked fit: {len(train)} rows, {selected["final_epochs"]} epochs, '
          f'lr={selected["final_lr"]}, seeds={selected["seeds"]}', flush=True)
    fits = []
    for seed in selected['seeds']:
        fit = lstm.fit_side(cfg, data, train, x.to_numpy(float), device,
                            seeds=(seed,), epochs=selected['final_epochs'], lr=selected['final_lr'])
        fits.append(fit)
        print(f'Seed {seed} fitted ({time.time()-started:.1f}s)', flush=True)
    fitted = dict(fits[0], states=[f['states'][0] for f in fits], epochs=[f['epochs'][0] for f in fits])
    bundle = lstm.bundle_for(cfg, fitted, list(x), data['elo_k'])
    bundle.update(dataset='v9-clean-v2', train_sha256=csv_checksum(lstm.DATA/'logistic_regression_enhanced/train.csv'),
                  base=dict(lstm.BASE), lrs=list(lstm.LRS), seeds=selected['seeds'])
    torch.save(bundle, model_out)
    loaded = torch.load(model_out, map_location='cpu', weights_only=True)
    vp = lstm.predict_with(loaded, data, val)
    np.testing.assert_array_equal(vp, lstm.predict_with(bundle, data, val))
    print('Weights reloaded; rebuilding test features...', flush=True)
    test = test_rows()
    logistic_regression_enhanced_test, rebuild_gap = check_logistic_regression_enhanced(test)
    history = load_matches()
    tp = lstm.predict(loaded, history, test)
    checks = verify_history_isolation(loaded, history, test, tp)
    summaries, exports, comparison = [], [], {}
    for split, rows, lp in [('val', val, vp), ('test', test, tp)]:
        logistic_regression_enhanced = validate_predictions(pd.read_csv(ROOT/f'reports/release/logistic_regression_enhanced_{split}.csv'), rows).p_team1.to_numpy()
        if split == 'test':
            np.testing.assert_array_equal(logistic_regression_enhanced, logistic_regression_enhanced_test)
        old = validate_predictions(pd.read_csv(lstm.REPORT/f'lstm_{split}.csv'), rows).p_team1.to_numpy()
        comparison[split] = dict(max_abs_probability_change=float(np.max(np.abs(lp-old))),
                                mean_abs_probability_change=float(np.mean(np.abs(lp-old))),
                                winner_changes=int(np.sum((lp>.5)!=(old>.5))),
                                gate_changes=int(np.sum(decisions(lp).accepted!=decisions(old).accepted)))
        fusion = apply_recipe(recipe, {'logistic_regression_enhanced': logistic_regression_enhanced, 'lstm': lp})
        for name, p in [('logistic_regression_enhanced', logistic_regression_enhanced), ('lstm', lp), ('logistic_regression_enhanced_lstm_mean', fusion)]:
            stats = summarize(p, rows.team1_won.to_numpy())
            lo, hi = accuracy_interval(p, rows.team1_won.to_numpy(), rows.date)
            summaries.append(dict(model=name, split=split, total=len(rows),
                full_accuracy=stats['full']['accuracy'], full_logloss=stats['full']['logloss'],
                kept=stats['selected']['n'], correct=stats['selected']['correct'], coverage=stats['coverage'],
                selected_accuracy=stats['selected']['accuracy'], selected_logloss=stats['selected']['logloss'],
                accuracy_ci_low=lo, accuracy_ci_high=hi))
            d = decisions(p)
            d.insert(0, 'match_id', rows.match_id.to_numpy())
            d['y_true'] = rows.team1_won.to_numpy()
            d['model'], d['split'] = name, split
            assert d.loc[~d.accepted, 'predicted_team'].isna().all()
            exports.append(d)
    assert all(csv_checksum(ROOT/rel)==h for rel,h in before.items())
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'summary.csv', index=False)
    pd.concat(exports, ignore_index=True).to_csv(out/'predictions.csv', index=False)
    manifest = dict(selected=selected, threshold=.60, fusion=recipe,
        python=platform.python_version(), torch=str(torch.__version__), device=str(device),
        historical_training=historical['training'], comparison_to_historical=comparison,
        logistic_regression_enhanced_rebuild_max_abs_diff=rebuild_gap, leak_checks=checks, protected_inputs=before,
        model_path=str(model_out.resolve().relative_to(ROOT)) if model_out.resolve().is_relative_to(ROOT) else str(model_out.resolve()),
        model_sha256=csv_checksum(model_out), seconds=time.time()-started,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_hashes={f'scripts/{name}.py':csv_checksum(ROOT/f'scripts/{name}.py') for name in
            ('evaluate_lstm_confidence','train_siamese_lstm','sequence_features','confidence','score_neural_models_test')})
    (out/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    lines=['# LSTM refit and 60% gate', '',
        f'selected recipe: {selected["label"]}, lr {selected["final_lr"]:g}, {selected["final_epochs"]} epochs, '
        f'seeds {", ".join(str(s) for s in selected["seeds"])}; CPU torch {torch.__version__}', '']
    for split,label in [('test','Test split'),('val','Validation split')]:
        lines += ['## '+label,'','| model | full accuracy | full log loss | kept | coverage | selective accuracy | selective log loss |','|---|---:|---:|---:|---:|---:|---:|']
        for r in summary[summary.split.eq(split)].itertuples():
            lines.append(f'| {r.model} | {r.full_accuracy:.2%} | {r.full_logloss:.5f} | {r.kept}/{r.total} | {r.coverage:.2%} | {r.selected_accuracy:.2%} | {r.selected_logloss:.5f} |')
        lines.append('')
    lines += ['| file | contents |', '|---|---|',
        '| [summary.csv](summary.csv) | metrics per model and split |',
        '| [predictions.csv](predictions.csv) | per-match decisions |',
        '| [run.json](run.json) | recipe, versions, leak checks |', '',
        '```powershell', 'python -B -m scripts.evaluation.evaluate_lstm_confidence --out <new directory>', '```', '']
    (out/'README.md').parent.mkdir(parents=True, exist_ok=True)
    (out/'README.md').write_text('\n'.join(lines), encoding='utf8')
    print(summary.to_string(index=False),flush=True)
    print(f'Completed: {out} ({time.time()-started:.1f}s)',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Refit the locked LSTM recipe and evaluate the existing 60% policy separately.')
    parser.add_argument('--out', type=Path, default=ROOT/'reports/lstm_confidence')
    parser.add_argument('--model-out', type=Path, help='New weights path; defaults to models/lstm/runs/<output-directory>/model.pt')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out, args.model_out)
