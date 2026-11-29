# reports 索引

[全部模型的准确率与损失](ALL_MODELS_RESULTS.md)：完整 18 模型、LSTM、融合及历史实验结果。

所有数字绑定 **v9-clean-v2** 快照（训练 7,260 / 验证 1,968 / 测试 2,159 场）。
正式模型未改动：随机森林（31 特征）、增强逻辑回归 的权重和已发布预测都在 `reports/release/`，由 `scripts.train_release_models verify` 核对。

## 里程碑报告

| 文件 | 里程碑 | 内容 | 关键数字 |
|---|---|---|---|
| [RANDOM_FOREST_31.md](RANDOM_FOREST_31.md) | 随机森林（31 特征） | 随机森林基线，31 个基础特征 | 验证 61.59% / 0.644188 |
| [LOGISTIC_REGRESSION_ENHANCED.md](LOGISTIC_REGRESSION_ENHANCED.md) | 增强逻辑回归 | 增强逻辑回归，41 个特征 | 验证 63.26% / 0.633779 |
| [CALIBRATION.md](CALIBRATION.md) | 概率校准评估 | 校准、分层、选择性预测、bootstrap CI | 测试 62.76% / 0.6332，ECE 0.0185 |
| [neural_models/MLP.md](neural_models/MLP.md) | 神经网络与融合（1/2） | MLP 分类器，41 列特征同口径 | val 63.47% / 0.6362，比 增强逻辑回归 差 0.0024 |
| [neural_models/LSTM.md](neural_models/LSTM.md) | 神经网络与融合（2/2） | 孪生 LSTM：双方近 10 场历史序列 + 增强逻辑回归 特征 | val 63.67% / 0.6336，与 增强逻辑回归 持平 |
| [neural_models/STACKING.md](neural_models/STACKING.md) | 神经网络与融合 | 融合：向前筛选选中 增强逻辑回归 + LSTM 各半 | val 0.63238，CI 跨零 |
| [neural_models/TEST.md](neural_models/TEST.md) | 神经网络与融合 | LSTM 与融合的最终测试（只评一次） | 融合 62.48% / 0.63197，比 增强逻辑回归 低 0.00127，CI 跨零 |
| [ablation/ABLATION.md](ablation/ABLATION.md) | Part 1 | 特征消融：8 组逐组删除 + 只留一组 | 图论实力最重要，Elo 冗余 |
| [basic_models/BASIC_MODELS.md](basic_models/BASIC_MODELS.md) | Part 1 | 朴素贝叶斯 + 单棵决策树 + 同 41 列随机森林 | 决策树过拟合曲线；NB 准确率会骗人 |
| [four_models/MODELS_COMPARISON.md](four_models/MODELS_COMPARISON.md) | Part 1 | 贝叶斯 / 逻辑回归 / 随机森林 / KNN 同条件对比 | 准确率几乎一样，log loss 差 2.4 倍 |

早期两轮融合实验在 `reports/model_experiments/`，结论是**没有融合方案能可靠超过 增强逻辑回归**。
主线 神经网络与融合：MLP（`scripts/train_mlp.py`）、孪生 LSTM（`scripts/train_siamese_lstm.py`）、融合（`scripts/stack_models.py`）、测试打分（`scripts/score_neural_models_test.py`）。

## 数据与图

| 路径 | 内容 |
|---|---|
| [dataset_profile.txt](dataset_profile.txt) | 原始 v9 数据探查（12 节，含质量检查） |
| [figures/ablation.png](../../reports/figures/ablation.png) | 消融瀑布图（含 95% CI） |
| [figures/selective.png](../../reports/figures/selective.png) | 覆盖度–准确率曲线，随机森林（31 特征） vs 增强逻辑回归 |
| [figures/reliability.png](../../reports/figures/reliability.png) | 可靠性图 + 预测分布 |

## 机器可读产物

| 路径 | 内容 |
|---|---|
| [release/metrics.json](../../reports/release/metrics.json) | 随机森林（31 特征）/增强逻辑回归 的 OOF 与验证指标（发布冻结） |
| [release/{random_forest_31,logistic_regression_enhanced}_{oof,val,test}.csv](../../reports/release) | 逐场预测：`match_id, y_true, p_team1, model` |
| [release/test_features.csv](../../reports/release/test_features.csv) | 测试期赛前特征（供分析取 tier） |
| [release/test_manifest.json](../../reports/release/test_manifest.json) | 测试集预测的生成说明 |
| [calibration/metrics.json](../../reports/calibration/metrics.json) | 概率校准评估 全部指标的机器可读版本 |
| [neural_models/mlp_metrics.json](../../reports/neural_models/mlp_metrics.json) | MLP 的 OOF / val / 与 增强逻辑回归 配对 bootstrap 指标 |
| [neural_models/lstm_metrics.json](../../reports/neural_models/lstm_metrics.json) | 孪生 LSTM 的候选、各折学习率、OOF / val 指标 |
| [neural_models/stacking_selection.json](../../reports/neural_models/stacking_selection.json) | 融合筛选结果与锁定配方（含输入文件哈希） |
| [neural_models/test_metrics.json](../../reports/neural_models/test_metrics.json) | 增强逻辑回归 / LSTM / 融合的测试指标、分层与选择性预测 |
| [neural_models/{lstm,stacking}_test.csv](../../reports/neural_models) | 测试期逐场预测 |
| [calibration/logistic_regression_enhanced_weights_summary.json](../../reports/calibration/logistic_regression_enhanced_weights_summary.json) | 增强逻辑回归 的 41 个特征系数（按绝对值排序） |
| [ablation/metrics.csv](../../reports/ablation/metrics.csv) | 17 个消融配置 × 两个口径的指标 |
| [ablation/predictions.csv](../../reports/ablation/predictions.csv) | 消融各配置的逐场预测（6 MB） |

## 生成命令

```powershell
python -B -m scripts.build_test_features   # 测试集预测（只应执行一次）
python -B -m scripts.ablation              # 消融表
python -B -m scripts.calibration_report             # 概率校准评估 报告
python -B -m scripts.make_figures          # 三张图（需要 matplotlib）
```

`scripts/selective_report.py` 是临时的覆盖率查看工具（可对任意预测文件跑），
正式口径以 **CALIBRATION.md** 为准，两者不要同时引用。
