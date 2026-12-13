"""Five-model report using every held-out match, without selective metrics."""
from scripts.reporting.documentation import document_path, write_document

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
    text = ['# 五种模型的完整留出集比较', '',
            '比较模型为增强逻辑回归、KNN、随机森林、LightGBM 和 MLP。'
            '五种模型均使用同一套 41 列赛前特征，训练集为 7,260 场。'
            '验证集 1,968 场、测试集 2,159 场；各模型对每场比赛均作判断，评估覆盖率为 100%。', '',
            '数据按时间划分：训练至 2025-09-30，开发验证为 2025-10-01 至 2026-03-31，'
            '测试为 2026-04-01 至 2026-10-31。模型配置沿用已有训练期选择记录，未根据本轮结果重新调参。', '']
    for split, title in [('test', '测试结果'), ('val', '开发验证结果')]:
        text += [f'## {title}', '', '| 模型 | 猜对 / 总场次 | 准确率 | 95% 区间 | log loss ↓ | Brier ↓ |',
                 '|---|---:|---:|---|---:|---:|']
        for r in metrics:
            if r['split'] == split:
                text.append(f'| {r["label"]} | {r["correct"]}/{r["n"]} | {r["acc"]:.2%} | '
                            f'[{r["acc_ci_low"]:.2%}, {r["acc_ci_high"]:.2%}] | {r["logloss"]:.4f} | {r["brier"]:.4f} |')
        text.append('')
    text += ['## 解读与局限', '',
             '这五种模型的测试准确率接近。KNN 的观测准确率略高，增强逻辑回归 的 log loss 最低；'
             '不能仅凭不到一个百分点的准确率差异就认定某模型明显优于其他模型。', '',
             '各模型均沿用训练侧镜像扩增；KNN 不使用时间权重，MLP 沿用已选中的不加权配置，'
             '其余模型沿用原训练配方。置信区间按比赛日重采样 2,000 次，随机种子为 20261129，'
             '不包含重新训练模型带来的不确定性。', '',
             '该测试集此前已被查看和比较，本表属于既有数据上的探索性比较，不是新的独立盲测。', '',
             '全部逐场预测见 [predictions.csv](predictions.csv)，指标见 [metrics.csv](metrics.csv)。', '']
    write_document(out/'README.md', '\n'.join(text))
    (out/'provenance.json').write_text(json.dumps(dict(source=str(source.relative_to(ROOT)),
        source_sha256=csv_checksum(source/'predictions.csv'), models=list(PRIMARY_MODELS),
        evaluation='all matches; 100% coverage; no row selection'), indent=2)+'\n', encoding='utf8')
    print(f'Full-coverage primary report: {document_path(out / "README.md")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'reports/confidence_primary')
    write_report(parser.parse_args().source.resolve())
