import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.core.confidence import accuracy_interval, decisions, summarize
from scripts.core.match_splits_and_metrics import ROOT, csv_checksum

MODELS = ('lstm', 'mlp', 'logistic_regression_enhanced', 'random_forest_41')
SOURCES = {'primary': ROOT/'reports/confidence_primary/predictions.csv',
           'lstm': ROOT/'reports/lstm_confidence/predictions.csv'}


def aligned(frame, model, split, reference):
    rows = frame.loc[frame.model.eq(model) & frame.split.eq(split)]
    if not rows.match_id.is_unique or set(rows.match_id) != set(reference.match_id):
        raise ValueError(f'Missing or duplicate matches: {model}/{split}')
    rows = rows.set_index('match_id').loc[reference.match_id]
    if not np.array_equal(rows.y_true.to_numpy(), reference.team1_won.to_numpy()):
        raise ValueError(f'Labels differ: {model}/{split}')
    probabilities = rows.p_team1.to_numpy(float)
    decisions(probabilities)  # Validate probabilities before combining them.
    return probabilities


def main(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    inputs = {key: csv_checksum(path) for key, path in SOURCES.items()}
    primary, recurrent = (pd.read_csv(SOURCES[key]) for key in ('primary', 'lstm'))
    summaries, exports = [], []
    for split in ('val', 'test'):
        reference = pd.read_csv(ROOT/('data/processed/clean_v2/logistic_regression_enhanced/val.csv' if split == 'val'
                                      else 'reports/release/test_features.csv'))
        assert len(reference) == (1968 if split == 'val' else 2159)
        assert reference.match_id.is_unique
        probabilities = {name: aligned(recurrent if name == 'lstm' else primary,
                                       name, split, reference) for name in MODELS}
        probabilities['four_model_mean'] = np.mean([probabilities[m] for m in MODELS], axis=0)
        probabilities['logistic_regression_enhanced_lstm_mean'] = (probabilities['logistic_regression_enhanced'] + probabilities['lstm']) / 2
        y = reference.team1_won.to_numpy()
        for name, p in probabilities.items():
            stats = summarize(p, y)
            lo, hi = accuracy_interval(p, y, reference.date)
            summaries.append(dict(model=name, split=split, total=len(p),
                full_correct=stats['full']['correct'], full_accuracy=stats['full']['accuracy'],
                full_logloss=stats['full']['logloss'], kept=stats['selected']['n'],
                correct=stats['selected']['correct'], coverage=stats['coverage'],
                selected_accuracy=stats['selected']['accuracy'], selected_logloss=stats['selected']['logloss'],
                accuracy_ci_low=lo, accuracy_ci_high=hi))
            result = decisions(p)
            result.insert(0, 'match_id', reference.match_id.to_numpy())
            result.insert(1, 'date', reference.date.to_numpy())
            result['y_true'], result['model'], result['split'] = y, name, split
            exports.append(result)
    assert all(csv_checksum(SOURCES[k]) == h for k, h in inputs.items())
    summary = pd.DataFrame(summaries)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out/'summary.csv', index=False)
    pd.concat(exports, ignore_index=True).to_csv(out/'predictions.csv', index=False)
    run = dict(models=list(MODELS), weights=[.25]*4, threshold=.60,
               source_files={k: str(p.relative_to(ROOT)) for k, p in SOURCES.items()},
               source_sha256=inputs, weight_fitting=False, source_script_sha256=csv_checksum(Path(__file__)),
               note='Fixed recipe, evaluated on previously inspected validation/test sets; no retraining or weight search.')
    (out/'run.json').write_text(json.dumps(run, indent=2)+'\n', encoding='utf8')
    labels = dict(lstm='LSTM (refitted on CPU)', mlp='MLP', logistic_regression_enhanced='enhanced logistic regression',
                  random_forest_41='random forest (41 features)', four_model_mean='four models, 25% each',
                  logistic_regression_enhanced_lstm_mean='release model and LSTM, 50% each')
    lines = ['# Four-model fusion', '',
        'recipe: 25% each (LSTM, MLP, enhanced logistic regression, random forest 41); probabilities averaged, then the 60% gate', '']
    for split, title in [('test', 'Test split'), ('val', 'Validation split')]:
        lines += ['## '+title, '', '| model | full accuracy | full log loss | kept | coverage | selective accuracy | selective log loss |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in summary.loc[summary.split.eq(split)].itertuples():
            lines.append(f'| {labels[r.model]} | {r.full_accuracy:.2%} | {r.full_logloss:.5f} | {r.kept}/{r.total} | {r.coverage:.2%} | {r.selected_accuracy:.2%} | {r.selected_logloss:.5f} |')
        r = summary.loc[summary.split.eq(split) & summary.model.eq('four_model_mean')].iloc[0]
        lines += ['', f'four-model selective accuracy 95% CI: [{r.accuracy_ci_low:.2%}, {r.accuracy_ci_high:.2%}]', '']
    lines += ['| file | contents |', '|---|---|',
              '| [summary.csv](summary.csv) | metrics per model and split |',
              '| [predictions.csv](predictions.csv) | per-match probabilities and decisions |',
              '| [run.json](run.json) | sources, checksums, recipe |', '',
              '```powershell', 'python -B -m scripts.evaluation.evaluate_four_model_fusion --out <new directory>', '```', '']
    (out/'README.md').parent.mkdir(parents=True, exist_ok=True)
    (out/'README.md').write_text('\n'.join(lines), encoding='utf8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a fixed 25% probability mean; weights are never fitted on val or test.')
    parser.add_argument('--out', type=Path, default=ROOT/'reports/four_model_fusion')
    main(parser.parse_args().out)
