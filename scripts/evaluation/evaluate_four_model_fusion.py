"""Evaluate a fixed 25% probability mean; do not fit weights on val or test."""
from scripts.reporting.documentation import document_path, write_document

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
    labels = dict(lstm='LSTM（本次 CPU 重训）', mlp='MLP', logistic_regression_enhanced='增强逻辑回归',
                  random_forest_41='随机森林（41 特征）', four_model_mean='四模型各 25%',
                  logistic_regression_enhanced_lstm_mean='增强逻辑回归 + LSTM 各 50%')
    lines = ['# LSTM + MLP + 逻辑回归 + 随机森林融合', '',
        '日期：2026-11-29。复用已有完整逐场概率，按比赛 ID 和标签严格对齐；不重新训练底模，不搜索融合权重。', '',
        '**配方：LSTM、MLP、增强逻辑回归、41 特征随机森林各占 25%。先平均所有底模概率，再应用 60% 门槛，不先过滤单模型结果。**', '',
        '使用本次 CPU 重训的 LSTM；其余使用当前五模型报告中的预测。训练集 7,260 场；验证集 1,968 场；测试集 2,159 场。', '']
    for split, title in [('test', '测试集'), ('val', '验证集')]:
        lines += ['## '+title, '', '| 模型 | 全场准确率 | 全场 log loss | 保留场次 | 覆盖率 | 筛选后准确率 | 筛选后 log loss |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in summary.loc[summary.split.eq(split)].itertuples():
            lines.append(f'| {labels[r.model]} | {r.full_accuracy:.2%} | {r.full_logloss:.5f} | {r.kept}/{r.total} | {r.coverage:.2%} | {r.selected_accuracy:.2%} | {r.selected_logloss:.5f} |')
        r = summary.loc[summary.split.eq(split) & summary.model.eq('four_model_mean')].iloc[0]
        lines += ['', f'四模型筛选后准确率的 95% 区间：[{r.accuracy_ci_low:.2%}, {r.accuracy_ci_high:.2%}]（按比赛日重采样 2,000 次）。', '']
    lines += ['## 解释与复现', '',
        '- 全场指标与筛选后指标对应不同比赛范围；筛选后成绩必须与覆盖率一起报告，各模型保留的比赛也不同。',
        '- 此前已查看测试集，本轮属于既有测试集上的探索性比较，不能当作新的独立盲测，也不根据结果继续搜索权重。',
        '- 本次只评估该固定融合配方，不改变默认预测入口或 Dashboard。',
        '- [汇总](summary.csv) · [逐场预测](predictions.csv) · [来源与配方](run.json)',
        '- 复现：`python -B -m scripts.evaluation.evaluate_four_model_fusion --out 新目录`。', '']
    write_document(out/'README.md', '\n'.join(lines))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'reports/four_model_fusion')
    main(parser.parse_args().out)
