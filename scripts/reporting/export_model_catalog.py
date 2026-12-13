"""Collect each saved model's metrics and provenance beside its weights."""
import json
from pathlib import Path

import pandas as pd

from scripts.core.match_splits_and_metrics import ROOT, csv_checksum
from scripts.training.model_registry import LABELS, MODEL_DIR, model_dir, model_path


def export_catalog():
    sources = {
        'all': ROOT/'reports/confidence/summary.csv',
        'primary': ROOT/'reports/confidence_primary/summary.csv',
        'lstm': ROOT/'reports/lstm_confidence/summary.csv',
        'fusion': ROOT/'reports/four_model_fusion/summary.csv',
    }
    frames = {key: pd.read_csv(path) for key, path in sources.items()}
    entries = [(name, label, name, 'primary' if name in set(frames['primary'].model) else 'all',
                model_path(name), None) for name, label in LABELS.items()]
    entries += [
        ('lstm', '孪生 LSTM', 'lstm', 'lstm', MODEL_DIR/'lstm/model.pt', None),
        ('logistic_regression_lstm_fusion', '增强逻辑回归 + 孪生 LSTM（各 50%）',
         'logistic_regression_enhanced_lstm_mean', 'fusion', None,
         {'models': ['logistic_regression_enhanced', 'lstm'], 'weights': [.5, .5]}),
        ('four_model_fusion', 'LSTM + MLP + 增强逻辑回归 + 随机森林（各 25%）',
         'four_model_mean', 'fusion', None,
         {'models': ['lstm', 'mlp', 'logistic_regression_enhanced', 'random_forest_41'], 'weights': [.25]*4}),
    ]
    catalog = []
    for name, label, source_name, source_key, weight, recipe in entries:
        frame = frames[source_key]
        rows = frame.loc[frame.model.eq(source_name)].copy()
        if set(rows.split) != {'val', 'test'} or len(rows) != 2:
            raise ValueError(f'Expected one validation and one test result: {name}')
        folder = model_dir(name) if name in LABELS else MODEL_DIR/name
        folder.mkdir(parents=True, exist_ok=True)
        rows['model'] = name
        rows['label'] = label
        rows.to_csv(folder/'metrics.csv', index=False)
        source = sources[source_key]
        metadata = dict(model=name, label=label, dataset='v9-clean-v2',
                        metrics_source=source.relative_to(ROOT).as_posix(),
                        metrics_source_model=source_name, metrics_source_sha256=csv_checksum(source),
                        predictions_source=(source.parent/'predictions.csv').relative_to(ROOT).as_posix(),
                        threshold=.60, dashboard_applies_threshold=False)
        if weight is not None:
            if not weight.is_file():
                raise FileNotFoundError(weight)
            metadata.update(weights=weight.relative_to(ROOT).as_posix(), weights_sha256=csv_checksum(weight))
        else:
            recipe = dict(recipe, method='probability_mean', threshold=.60,
                          filter_after_fusion=True, learned_weights=False)
            (folder/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n',encoding='utf8')
            metadata['recipe'] = (folder/'recipe.json').relative_to(ROOT).as_posix()
        (folder/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        row = rows.loc[rows.split.eq('test')].iloc[0]
        catalog.append(dict(model=name, label=label, directory=folder.relative_to(ROOT).as_posix(),
                            full_accuracy=row.full_accuracy, full_logloss=row.full_logloss,
                            selected_accuracy=row.selected_accuracy, selected_logloss=row.selected_logloss,
                            coverage=row.coverage))
    result = pd.DataFrame(catalog)
    result.to_csv(MODEL_DIR/'index.csv',index=False)
    return result


if __name__ == '__main__':
    result = export_catalog()
    print(f'Indexed {len(result)} models and fusion recipes in models/index.csv')
