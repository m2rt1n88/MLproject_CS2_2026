import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.training.model_registry import PRIMARY_MODELS, LABELS
from scripts.core.match_splits_and_metrics import ROOT, csv_checksum, probability_metrics, validate_predictions


def write_report(source):
    source = Path(source)
    pred = pd.read_csv(source/'predictions.csv')
    out = ROOT/'reports/primary_models'
    out.mkdir(parents=True, exist_ok=True)
    metrics, checked = [], []
    for split, path in [('val', ROOT/'data/processed/clean_v2/logistic_regression_enhanced/val.csv'),
                        ('test', ROOT/'reports/release/test_features.csv')]:
        rows = pd.read_csv(path, parse_dates=['date'])
        for name in PRIMARY_MODELS:
            table = pred.loc[pred.model.eq(name) & pred.split.eq(split),
                             ['match_id', 'y_true', 'p_team1', 'model']]
            table = validate_predictions(table, rows)
            correct = (table.p_team1.to_numpy() > .5) == table.y_true.to_numpy()
            daily = pd.DataFrame({'day': rows.date.dt.normalize(), 'correct': correct}).groupby('day').correct.agg(['sum', 'size']).to_numpy()
            rng = np.random.default_rng(20261129)
            sampled = daily[rng.integers(len(daily), size=(2000, len(daily)))].sum(axis=1)
            lo, hi = np.quantile(sampled[:, 0]/sampled[:, 1], [.025, .975])
            metrics.append(dict(model=name, label=LABELS[name], split=split, n=len(table),
                                correct=int(correct.sum()), **probability_metrics(table),
                                acc_ci_low=lo, acc_ci_high=hi))
            checked.append(table.assign(split=split))
    pd.DataFrame(metrics).to_csv(out/'metrics.csv', index=False)
    pd.concat(checked, ignore_index=True).to_csv(out/'predictions.csv', index=False)
    text = ['# Primary models over the full held-out sets', '',
            'The compared models are the enhanced logistic regression, KNN, random forest, LightGBM and MLP. '
            'All five share the same 41 pre-match columns and the same 7,260-match training split. '
            'Validation holds 1,968 matches and the test split 2,159; every model scores every match, so coverage is 100%.', '',
            'Splits are chronological: training until 2025-09-30, development validation 2025-10-01 to 2026-03-31, '
            'test 2026-04-01 to 2026-10-31. Model settings follow the existing training-period selections and were not '
            'retuned on these results.', '']
    for split, title in [('test', 'Test results'), ('val', 'Development validation results')]:
        text += [f'## {title}', '', '| model | correct / matches | accuracy | 95% interval | log loss | Brier |',
                 '|---|---:|---:|---|---:|---:|']
        for r in metrics:
            if r['split'] == split:
                text.append(f'| {r["label"]} | {r["correct"]}/{r["n"]} | {r["acc"]:.2%} | '
                            f'[{r["acc_ci_low"]:.2%}, {r["acc_ci_high"]:.2%}] | {r["logloss"]:.4f} | {r["brier"]:.4f} |')
        text.append('')
    text += ['', '| file | contents |', '|---|---|',
             '| [predictions.csv](predictions.csv) | per-match probabilities |',
             '| [metrics.csv](metrics.csv) | metrics per model and split |',
             '| [provenance.json](provenance.json) | source file and sha256 |', '']
    (out/'README.md').parent.mkdir(parents=True, exist_ok=True)
    (out/'README.md').write_text('\n'.join(text), encoding='utf8')
    (out/'provenance.json').write_text(json.dumps(dict(source=str(source.relative_to(ROOT)),
        source_sha256=csv_checksum(source/'predictions.csv'), models=list(PRIMARY_MODELS),
        evaluation='all matches; 100% coverage; no row selection'), indent=2)+'\n', encoding='utf8')
    print(f'Full-coverage primary report: {out / "README.md"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Five-model report over every held-out match, without selective metrics.')
    parser.add_argument('--source', type=Path, default=ROOT/'reports/confidence_primary')
    write_report(parser.parse_args().source.resolve())
