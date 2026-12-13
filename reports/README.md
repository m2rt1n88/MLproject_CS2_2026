# reports/ 目录说明

本目录存放**全部实验的数值产物**：指标表、逐场概率、运行元数据和图表。
文字性说明（方法、结论、讨论）不写在这里，见根目录 [README.md](../README.md) 与 `CS2 Match Prediction.pptx`。

目录按"证据层级"而非时间排列。**报告中引用的每个数字，都应该能在这里找到对应的 `summary.csv` 或 `metrics.json`。**

## 1. 先看哪里

根 README 的"测试集结果"表各行全部由下面四个目录提供：`release/` 给出冻结基准，其余三个给出各模型的逐场概率与门槛指标。除此之外的目录都是支撑实验或历史记录。

| 目录 | 内容 | 生成命令 |
|---|---|---|
| `release/` | 两个冻结模型（随机森林 31 特征、增强逻辑回归）的逐场概率与指标，是全项目的基准数据源 | `python -B -m scripts.training.train_release_models`、`python -B -m scripts.features.build_test_features` |
| `confidence_primary/` | 默认五模型（增强逻辑回归、KNN、随机森林 41、LightGBM 增强、MLP）的 60% 门槛评估 | `python -B -m scripts.evaluation.evaluate_confidence` |
| `lstm_confidence/` | 孪生 LSTM 单独评估，及"增强逻辑回归 + LSTM 各 50%"融合 | `python -B -m scripts.evaluation.evaluate_lstm_confidence --out reports/lstm_confidence` |
| `four_model_fusion/` | LSTM + MLP + 增强逻辑回归 + 随机森林各 25% 融合 | `python -B -m scripts.evaluation.evaluate_four_model_fusion --out reports/four_model_fusion` |

注意：后两条命令要求输出目录是新的或空的，重跑时请改用 `*_repro` 之类的新目录名，不要覆盖现有结果。

数据划分固定为 v9-clean-v2：训练 7,260 场、验证 1,968 场、测试 2,159 场；训练期五折留出（OOF）6,185 场。
准确率越高越好，log loss 越低越好；`selected_*` 列只统计通过 60% 门槛保留的比赛，不能替代 `full_*` 全场成绩。

## 2. 支撑实验

这些结果用于论证特征选择、模型选择和概率质量，是报告分析章节的依据。

| 目录 | 内容 | 生成命令 |
|---|---|---|
| `ablation/` | 41 维特征按组删除（Elo / 近期状态 / 阵容 / 地图池）的消融对比，含显著性列 | `python -B -m scripts.features.ablation` |
| `calibration/` | 概率校准指标与增强逻辑回归权重摘要 | `python -B -m scripts.evaluation.calibration_report` |
| `ceiling_audit/` | 贝叶斯上限识别性审计：回答"这个任务的理论天花板在哪" | `python -B -m scripts.evaluation.audit_bayes_ceiling` |
| `neural_models/` | MLP、孪生 LSTM、stacking 的 OOF/val/test 逐场结果、指标与测试清单 | `python -B -m scripts.training.train_mlp`、`scripts.training.train_siamese_lstm`、`scripts.training.stack_models`、`scripts.evaluation.score_neural_models_test` |
| `basic_models/` | 决策树、朴素贝叶斯、AdaBoost、SVM 等基础模型对比，用于选参 | `python -B -m scripts.training.train_basic_models` |
| `four_models/` | 早期四模型对比与 KNN 的 k 值扫描（`knn_sweep.csv`） | `python -B -m scripts.evaluation.four_models` |
| `primary_models/` | 五模型指标汇总表，`provenance.json` 记录它由 `confidence_primary/` 派生 | `python -B -m scripts.evaluation.report_primary_models` |
| `figures/` | 报告与 PPT 用图：消融、基础模型、四模型、可靠性曲线、选择性预测曲线 | `python -B -m scripts.reporting.make_figures` 等 |

## 3. 历史与探索（结论以第 1 节为准）

这些目录保留了探索过程，**不代表最终方案**。其中个别目录的数字口径与正式结果不同，直接引用会与根 README 冲突。

| 目录 | 内容 | 生成命令 |
|---|---|---|
| `confidence/` | 18 个模型/变体的全量门槛评估（`--all-variants`）。`archived_validation.csv` 是从 `model_experiments/stacking` 归档的旧验证行，`qa.json` 是当时的质检快照 | `python -B -m scripts.evaluation.evaluate_confidence --all-variants` |
| `confidence_cascade/` | 级联门槛方案（两段式筛选） | `python -B -m scripts.experiments.evaluate_confidence_cascade` |
| `confidence_training/` | 只在训练期确定门槛的版本 | `python -B -m scripts.experiments.evaluate_confidence_training` |
| `map_confidence_patch/` | 地图置信度修正补丁 | `python -B -m scripts.experiments.evaluate_map_confidence_patch` |
| `published_roster_proxy/` | 公开阵容信息代理特征的试验（参考数据 `data/reference/valve_global_monthly/` 已从交付中移除，重跑前需重新获取） | `python -B -m scripts.experiments.evaluate_published_roster` |
| `model_experiments/` | 选参与 stacking 的搜索记录：`stacking`、`stacking_broad`、`logistic_regression_enhanced_optimization`、`logistic_regression_enhanced_clean_v2`（含 `families`、`retune`、`roster_map_trial`） | `scripts.model_families.experiment_stacking`、`scripts.model_families.retrain_logistic_regression_clean` 等 |
| `predictions/` | 早期基线的逐场概率，如 `val/elo.csv` | `python -B -m scripts.experiments.evaluate_elo_baseline` |

## 4. 校验快照（根目录）

| 文件 | 内容 |
|---|---|
| `elo_validation.json` | Elo 的 K 值在验证集上的扫描结果，选中 `k = 32`；序列特征构造会读取它 |

## 5. 文件命名约定

| 文件名 | 含义 |
|---|---|
| `summary.csv` | 各模型 × 各划分的汇总指标（准确率、log loss、Brier、覆盖率、置信区间） |
| `metrics.csv` / `metrics.json` | 同上，用于只比较模型、不做门槛筛选的实验 |
| `predictions.csv` / `*_{oof,val,test}.csv` | 逐场概率明细，每行一场比赛，含 `p_team1` 与标签 |
| `run.json` | 可复现性记录：base commit、阈值、各划分样本数、Python/库版本、全部输入文件的 sha256 |
| `locked_settings.json` | 本次运行锁定的超参数 |
| `test_manifest.json` | 测试集清单：日期范围、样本数、权重与配方的 sha256 |
| `selection.json` | 选参结果，记录被选中的配置与候选得分 |
| `provenance.json` | 派生关系，说明该结果由哪个目录的哪个文件生成 |

## 6. 维护规则

1. **不要手改本目录的任何 CSV/JSON。** 所有文件都由脚本生成，手改会让 `run.json` 里的 sha256 校验失败。
2. **不要删除第 1、2 节之外被代码引用的文件。** 具体依赖：
   - `reports/confidence/{summary,predictions}.csv`：`models/` 下 21 个模型目录（含 `models/baselines/`）中有 13 个的 `metadata.json` 指向它，`tests/test_model_layout.py` 会逐个校验 sha256。
  - `reports/confidence_primary/summary.csv`（5 个模型）、`reports/lstm_confidence/summary.csv`、`reports/four_model_fusion/summary.csv`：其余模型的 `metadata.json` 指向这些，同样被 sha256 校验。
   - `reports/release/*`、`reports/neural_models/mlp_{oof,val}.csv`：`scripts.evaluation.evaluate_confidence` 的基准输入，也写入 `run.json` 的校验清单。
   - `reports/basic_models/metrics.csv`、`reports/four_models/knn_sweep.csv`、`reports/neural_models/mlp_metrics.json`、`reports/model_experiments/logistic_regression_enhanced_clean_v2/families/selection.json`：`scripts.training.model_registry.locked_settings()` 重建默认五模型时逐个读取。
   - `reports/predictions/val/elo.csv`：`tests/test_training_protocol.py` 断言其存在。
3. 重新跑实验时用 `--out` 指定新目录，不要覆盖已有结果；README 中标注的复现命令统一使用 `*_repro` 后缀。
4. 新增实验目录后，请在本文件第 2 或第 3 节补一行说明，注明生成命令与状态。

## 7. 体积

当前共约 43 MB，其中 `model_experiments/`（13 MB）、`confidence/`（7.5 MB）、`ablation/`（6 MB）占比最大，主要是逐场概率明细。
若交付需要压缩体积，可只保留第 1 节与第 2 节的 `summary.csv` / `metrics.json`，但必须同时保留第 6 节列出的依赖文件，否则 `python -m unittest discover -s tests` 会失败。
