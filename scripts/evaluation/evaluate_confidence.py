import argparse
import json
import platform
import subprocess

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.features.build_test_features import (RAW, build_features, build_strength, check_against_release,
                                         clean, events_for_history, load_tiers, past_features)
from scripts.core.confidence import DEFAULT_THRESHOLD, accuracy_interval, decisions, summarize
from scripts.training.model_registry import (EXPERIMENTS, LABELS, MODEL_DIR, fit_model, locked_settings,
                                       probabilities, PRIMARY_MODELS, model_path, load_model)
from scripts.core.match_splits_and_metrics import ROOT, csv_checksum, validate_predictions, verify_snapshot
from scripts.training.train_release_models import partition, verify

OUT = ROOT / 'reports/confidence'


def test_features():
    verify_snapshot()
    print('Rebuilding test features from the frozen raw snapshot...', flush=True)
    matches, maps, raw_maps, _ = clean(
        pd.read_csv(RAW / 'cs2_all_tiers_games.csv', low_memory=False), load_tiers())
    base = build_features(matches, maps)
    roster = past_features(matches, maps, events_for_history(raw_maps, matches))
    strength = build_strength(matches, maps)
    features = base.merge(roster, on='match_id', validate='one_to_one').merge(
        strength, on='match_id', validate='one_to_one')
    check_against_release(features)
    test = features.loc[features.split.eq('test')].reset_index(drop=True)
    assert len(test) == 2159 and test.match_id.is_unique
    assert test.date.ge('2026-04-01').all() and test.date.lt('2026-11-01').all()
    return test


def summary_row(name, split, rows, p):
    stats = summarize(p, rows.team1_won.to_numpy())
    lo, hi = accuracy_interval(p, rows.team1_won.to_numpy(), rows.date)
    # Equal coverage is descriptive, not an online threshold; ties broken by match ID.
    order = np.lexsort((rows.match_id.to_numpy(), -np.maximum(p, 1-p)))
    half = order[:len(rows)//2]
    selected = stats['selected']
    return dict(model=name, label=LABELS.get(name, name), split=split, total=len(rows),
                full_accuracy=stats['full']['accuracy'], full_logloss=stats['full']['logloss'],
                full_brier=stats['full']['brier'], kept=selected['n'], correct=selected['correct'],
                coverage=stats['coverage'], selected_accuracy=selected['accuracy'],
                selected_logloss=selected['logloss'], selected_brier=selected['brier'],
                accuracy_ci_low=lo, accuracy_ci_high=hi,
                rejected_accuracy=stats['rejected']['accuracy'],
                top_half_n=len(half), top_half_accuracy=float(((p[half] > .5) ==
                                                rows.team1_won.to_numpy()[half]).mean()))


def verify_reference(name, p, rows, split, historical):
    reference = None
    if name in ('random_forest_31', 'logistic_regression_enhanced'):
        reference = pd.read_csv(ROOT / f'reports/release/{name}_{split}.csv')
    elif split == 'val' and name in historical.model.unique():
        reference = historical.loc[historical.model.eq(name)]
    elif split == 'val' and name == 'mlp':
        reference = pd.read_csv(ROOT / 'reports/neural_models/mlp_val.csv')
    elif split == 'val' and name == 'frozen_elo':
        reference = pd.read_csv(ROOT / 'reports/predictions/val/elo.csv')
    if reference is None:
        return None
    ref = validate_predictions(reference, rows).p_team1.to_numpy()
    np.testing.assert_allclose(p, ref, rtol=0, atol=1e-6, err_msg=f'{name}/{split} reproduction')
    np.testing.assert_array_equal(p > .5, ref > .5)
    np.testing.assert_array_equal(decisions(p).accepted, decisions(ref).accepted)
    return dict(model=name, split=split, max_probability_difference=float(np.max(np.abs(p-ref))),
                classification_and_gate_identical=True)


def archive_results(val):
    """Apply the same rule to all saved historical fusion candidates; validation only."""
    results = []
    for group in ('stacking', 'stacking_broad'):
        path = EXPERIMENTS / group / 'validation_predictions.csv'
        frame = pd.read_csv(path)
        assert frame.match_id.is_unique and set(frame.match_id) == set(val.match_id)
        frame = frame.set_index('match_id').loc[val.match_id].reset_index()
        np.testing.assert_array_equal(frame.team1_won, val.team1_won)
        for col in frame.columns:
            if col in ('match_id', 'date', 'team1', 'team2', 'team1_won', 'fold'):
                continue
            row = summary_row(col, 'val', val, frame[col].to_numpy(float))
            row['source'] = str(path.relative_to(ROOT)).replace('\\', '/')
            results.append(row)
    pd.DataFrame(results).to_csv(OUT / 'archived_validation.csv', index=False)
    return len(results)


def write_report(summary, manifest):
    def percent(v):
        return '—' if pd.isna(v) else f'{v:.2%}'
    text = ['# Confidence gating', '',
            f'{manifest["model_count"]} models; gate max(p, 1-p) >= 0.60; unchanged probabilities', '']
    for split, title in [('test', 'Test split: 2026-04-01 to 2026-10-31, 2,159 matches'),
                         ('val', 'Development validation: 2025-10-01 to 2026-03-31, 1,968 matches')]:
        text += [f'## {title}', '',
                 '| model | full accuracy | kept | coverage | selective accuracy | 95% interval | full log loss | top-half accuracy |',
                 '|---|---:|---:|---:|---:|---|---:|---:|']
        for r in summary.loc[summary.split.eq(split)].itertuples():
            ci = f'[{percent(r.accuracy_ci_low)}, {percent(r.accuracy_ci_high)}]'
            text.append(f'| {r.label} | {percent(r.full_accuracy)} | {r.kept} | {percent(r.coverage)} | '
                        f'{percent(r.selected_accuracy)} | {ci} | {r.full_logloss:.4f} | {percent(r.top_half_accuracy)} |')
        text.append('')
    text += ['## Files', '',
             '| file | contents |', '|---|---|',
             '| [summary.csv](summary.csv) | metrics per model and split |',
             '| [predictions.csv](predictions.csv) | per-match decisions, `accepted` flags abstention |',
             '| [run.json](run.json) | settings, versions, input checksums |',
             (('| [archived_validation.csv](archived_validation.csv) | validation rows of the historical fusion candidates |'
               if manifest['archived_rows'] else ''), ''),
             '## Reproduction', '', '```powershell', 'python -m pip install -r requirements.txt',
             'python -B -m scripts.evaluation.evaluate_confidence' + (' --all-variants' if manifest['model_count'] > 5 else ''),
             'python -B -m unittest discover -s tests', '```', '']
    (OUT / 'README.md').parent.mkdir(parents=True, exist_ok=True)
    (OUT / 'README.md').write_text('\n'.join(text), encoding='utf8')


def main(all_variants=False):
    global OUT
    OUT = ROOT / ('reports/confidence' if all_variants else 'reports/confidence_primary')
    names = tuple(LABELS) if all_variants else PRIMARY_MODELS
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    protected = [*ROOT.glob('data/processed/clean_v2/**/*.csv'),
                 ROOT/'data/processed/clean_v2/manifest.json',
                 ROOT/'models/random_forest_31/model.joblib', ROOT/'models/logistic_regression_enhanced/model.joblib',
                 *ROOT.glob('reports/release/*'), *ROOT.glob('reports/neural_models/*.csv')]
    before = {str(p.relative_to(ROOT)): csv_checksum(p) for p in protected if p.is_file()}
    verify()
    train, val = partition('train'), partition('val')
    test = test_features()
    settings = locked_settings()
    (OUT / 'locked_settings.json').write_text(json.dumps(settings, indent=2)+'\n', encoding='utf8')
    historical = pd.read_csv(EXPERIMENTS/'logistic_regression_enhanced_clean_v2/families/val.csv')
    summaries, exports, checks = [], [], []
    for name in names:
        print(f'Fitting/loading {name} with fixed configuration...', flush=True)
        model = fit_model(name, train, settings)
        path = model_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if name not in ('random_forest_31', 'logistic_regression_enhanced'):
            joblib.dump(model, path, compress=3)
        loaded = load_model(name)
        for split, rows in [('val', val), ('test', test)]:
            p = probabilities(loaded, rows)
            check = verify_reference(name, p, rows, split, historical)
            if check:
                checks.append(check)
            result = summary_row(name, split, rows, p)
            summaries.append(result)
            output = decisions(p)
            output.insert(0, 'match_id', rows.match_id.to_numpy())
            output.insert(1, 'date', rows.date.to_numpy())
            output['y_true'] = rows.team1_won.to_numpy()
            output['model'], output['split'] = name, split
            exports.append(output)
            print(f'  {split}: full={result["full_accuracy"]:.4%}, '
                  f'kept={result["kept"]}/{result["total"]}, selected={result["selected_accuracy"]}', flush=True)
        # Preserve completed model results if a later model needs environment repair.
        pd.DataFrame(summaries).to_csv(OUT/'summary.csv', index=False)
    count = archive_results(val) if all_variants else 0
    after = {str(p.relative_to(ROOT)): csv_checksum(p) for p in protected if p.is_file()}
    assert before == after, 'Frozen input or release files changed'
    summary = pd.DataFrame(summaries)
    pd.concat(exports, ignore_index=True).to_csv(OUT/'predictions.csv', index=False)
    import lightgbm, sklearn
    manifest = dict(base_commit='cbf8e4', head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), threshold=DEFAULT_THRESHOLD,
        model_count=len(names), train_n=len(train), val_n=len(val), test_n=len(test),
        archived_rows=count, python=platform.python_version(), sklearn=sklearn.__version__,
        lightgbm=lightgbm.__version__, settings=settings, reproduction=checks,
        frozen_files_unchanged=True, input_checksums=before)
    (OUT/'run.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
    write_report(summary, manifest)
    from scripts.evaluation.report_primary_models import write_report as write_primary_report
    write_primary_report(OUT)
    print(f'Completed: {OUT / "README.md"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Reproduce existing models and evaluate a predeclared 60% abstention policy.')
    parser.add_argument('--all-variants', action='store_true', help='Include all 18 historical model variants')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.all_variants)
