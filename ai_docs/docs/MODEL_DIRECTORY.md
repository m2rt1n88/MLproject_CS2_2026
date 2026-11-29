# 模型文件目录

模型统一存放于项目根目录的 `models/`，每种模型或融合方案使用一个以实际名称命名的文件夹。[完整索引](../../models/index.csv) 包含测试集准确率、损失、筛选后准确率和覆盖率。

| 目录 | 模型 |
|---|---|
| `random_forest_31/` | 随机森林，31 特征 |
| `random_forest_41/` | 随机森林，41 特征 |
| `logistic_regression/` | 基础逻辑回归 |
| `logistic_regression_enhanced/` | 增强逻辑回归 |
| `knn/` | KNN |
| `mlp/` | 多层感知机 |
| `lstm/` | 孪生 LSTM |
| `lightgbm_basic/` | 基础特征 LightGBM |
| `lightgbm_roster_map/` | 阵容与地图特征 LightGBM |
| `lightgbm_enhanced/` | 增强特征 LightGBM |
| `adaboost/` | AdaBoost |
| `linear_svm/` | 线性 SVM 历史对照 |
| `naive_bayes/` | 选参后的高斯朴素贝叶斯 |
| `naive_bayes_default/` | 默认参数高斯朴素贝叶斯 |
| `decision_tree/` | 决策树 |
| `bradley_terry/` | Bradley–Terry 队伍模型 |
| `bradley_terry_context/` | 加入赛前特征的 Bradley–Terry |
| `rolling_elo/` | 滚动 Elo 基准 |
| `frozen_elo/` | 固定 Elo 基准 |
| `logistic_regression_lstm_fusion/` | 增强逻辑回归与孪生 LSTM，各占 50% |
| `four_model_fusion/` | LSTM、MLP、增强逻辑回归与 41 特征随机森林，各占 25% |

每个目录都有 `metrics.csv` 和 `metadata.json`。前者保存验证集与测试集的准确率、log loss 和覆盖率；后者记录权重、指标以及逐场预测的来源。

18 个表格模型使用 `model.joblib`。孪生 LSTM 本次 CPU 重训的权重为 `lstm/model.pt`；历史选参训练入口使用独立的 `selected_training.pt`，该历史权重未随原提交提供。两个融合方案使用 `recipe.json` 保存参与模型、权重和筛选顺序，没有独立训练的网络权重。

主预测入口仍支持增强逻辑回归、KNN、41 特征随机森林、增强 LightGBM 和 MLP；`--model all-variants` 支持全部 18 个表格模型。LSTM 和融合使用独立评估入口。置信度筛选在预测或融合后执行，不再作为模型存放分类；Dashboard 直接展示概率。

历史实现迁入 `scripts/model_families/`，选参和历史比较数据迁入 `reports/model_experiments/`。部分历史实验仍需原始独立权重或外部数据库，不能用当前发布权重替代。

模型目录的指标是已有报告的汇总，不会触发重新训练。更新原始报告后，在项目根目录运行 `python -B -m scripts.export_model_catalog` 更新索引和各模型指标。
