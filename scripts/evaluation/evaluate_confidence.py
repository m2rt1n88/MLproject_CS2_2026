"""Reproduce existing models and evaluate a predeclared 60% abstention policy."""
from scripts.reporting.documentation import document_path, write_document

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
    text = ['# 全模型置信度筛选', '',
            '基于 cbf8e4。所有模型保留原始概率；仅在 max(p, 1-p) ≥60% 且不平局时输出获胜队伍。'
            '低于门槛时 decision=abstain、predicted_team 留空。不删训练样本、不依预测正确与否选比赛。', '',
            f'{manifest["model_count"]} 个已有模型/变体使用完整 7,260 场训练数据与既有固定配置，未根据本次验证/测试结果调参。'
            '随机森林（31 特征）/增强逻辑回归 直接使用发布权重，其余按该提交已有配方重建。', '']
    for split, title in [('test', '测试集：2026-04-01 至 2026-10-31，2,159 场'),
                         ('val', '开发验证集：2025-10-01 至 2026-03-31，1,968 场')]:
        text += [f'## {title}', '',
                 '| 模型 | 全场准确率 | 保留场次 | 覆盖率 | 筛选准确率 | 95% 区间 | 全场 log loss | 仅保留一半准确率 |',
                 '|---|---:|---:|---:|---:|---|---:|---:|']
        for r in summary.loc[summary.split.eq(split)].itertuples():
            ci = f'[{percent(r.accuracy_ci_low)}, {percent(r.accuracy_ci_high)}]'
            text.append(f'| {r.label} | {percent(r.full_accuracy)} | {r.kept} | {percent(r.coverage)} | '
                        f'{percent(r.selected_accuracy)} | {ci} | {r.full_logloss:.4f} | {percent(r.top_half_accuracy)} |')
        text.append('')
    text += ['## 怎么使用与理解', '',
             '- max(p, 1-p) 是模型给预测获胜方的概率，不是实际正确率保证。不同模型的概率校准不同；同样 60% 门槛不等于同样覆盖率。默认朴素贝叶斯尤其容易过度自信。',
             '- 预测入口：`python -B -m scripts.apps.predict_matchup "Team Falcons" "TYLOO" --model logistic_regression_enhanced`；用 `--model all` 输出主要 5 个模型，`--model all-variants` 输出历史全部 18 个模型；默认门槛 0.60。',
             '- 概率保留用于诊断；只把 accepted=true 的 predicted_team 当作胜负判断。55%/45% 输出“把握不足”；35%/65% 输出队二；恰好 60% 接受。',
             '- 自有赛前特征 CSV 可用 `python -B -m scripts.apps.predict_confidence --input features.csv --model all --out predictions.csv`，不需要赛果标签。',
             '- “仅保留一半”是批次内按置信度排序的描述性对照，不用于线上门槛；同分按 match_id 升序取前 floor(N/2) 场。',
             '- 所有模型使用相同比赛集合，但既有配方的特征、权重和校准不同。KNN 无时间权重；MLP 使用原选中的不加权配置；其余沿用原配方。',
             '- 固定 Elo 用 train 的评分同时预测 val/test，不吸收 val 标签；与旧脚本“test 前用 train+val 更新评分”的配置不同。滚动 Elo 及其他模型历史特征仅吸收预测当日之前已结束的比赛。',
             '- 准确率区间按比赛日聚类 bootstrap 2,000 次，种子 20261129，固定已训练模型和筛选集合。筛选子集成绩不能当作全场成绩；原测试集此前已查看，本轮属于既有测试集上的比较实验。',
             '- 孪生 LSTM 与 增强逻辑回归 + LSTM 融合已有独立代码和历史报告（docs/LSTM_FUSION.md），未纳入本次模型列表；概率校准评估 是评估流程，不是独立预测模型。',
             ('- 历史融合/堆叠候选的验证结果见 [archived_validation.csv](archived_validation.csv)，没有测试预测。'
              if manifest['archived_rows'] else '- 主要模型比较不包含历史融合候选；历史完整结果保留在 reports/confidence。'),
             '- 汇总：[summary.csv](summary.csv)；逐场含弃权标记：[predictions.csv](predictions.csv)；运行与复现核验：[run.json](run.json)。', '',
             '## 复现', '', '```powershell', 'python -m pip install -r requirements.txt',
             'python -B -m scripts.evaluation.evaluate_confidence' + (' --all-variants' if manifest['model_count'] > 5 else ''),
             'python -B -m unittest discover -s tests', '```', '',
             '新权重位于 models（可重建，不随 Git 提交）；所有输入数据与发布模型、预测文件均校验未改。', '']
    write_document(OUT / 'README.md', '\n'.join(text))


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
    (OUT / 'locked_settings.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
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
    (OUT/'run.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    write_report(summary, manifest)
    from scripts.evaluation.report_primary_models import write_report as write_primary_report
    write_primary_report(OUT)
    print(f'Completed: {document_path(OUT / "README.md")}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-variants', action='store_true', help='Include all 18 historical model variants')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.all_variants)
