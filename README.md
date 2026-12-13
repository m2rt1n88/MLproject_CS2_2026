# CS2 职业比赛胜负预测

本项目使用比赛开始前可获得的历史信息，预测 CS2 职业比赛中队一获胜的概率。项目包含数据清洗、赛前特征构建、传统机器学习模型、神经网络、概率融合、置信度筛选和离线 Dashboard。

## 项目内容

- **表格模型**：逻辑回归、随机森林、KNN、LightGBM、MLP，以及 SVM、AdaBoost、朴素贝叶斯、决策树、Bradley–Terry 和 Elo 等对照模型。12 个对照/消融模型单独存放在 `models/baselines/`，只用于比较，不参与默认预测入口。
- **序列模型**：孪生 LSTM，利用双方更早比赛日的历史序列，并结合 增强逻辑回归 的赛前特征。
- **融合方案**：增强逻辑回归 与 LSTM 各占 50%；LSTM、MLP、增强逻辑回归 与 41 特征随机森林各占 25%。均先融合概率，再应用输出门槛。
- **结果展示**：离线 Dashboard 使用冻结 增强逻辑回归，为已保存对阵和自选队伍展示胜率。

当前默认批量预测列表为 增强逻辑回归、KNN、41 特征随机森林、增强 LightGBM、MLP。`--model all-variants` 可调用原有 18 个模型/变体。LSTM 与融合已有训练和评估代码，但尚未接入按队名预测的命令行入口。

## 数据与评估

整场比赛实验使用固定的 v9-clean-v2 数据，共 11,387 场，按时间划分：

| 数据划分 | 场次 | 时间范围 |
|---|---:|---|
| 训练集 | 7,260 | 至 2025-09-30 |
| 验证集 | 1,968 | 2025-10-01 至 2026-03-31 |
| 测试集 | 2,159 | 2026-04-01 至 2026-10-31 |

赛前特征包括 Elo、近期表现、历史交手、阵容与选手历史、地图表现、图论实力及休息时间等。LSTM 的历史序列只使用更早比赛日的记录。参数选择使用训练期向前划分；本次 LSTM 重训沿用已锁定配置，融合评估没有根据测试结果搜索权重。

**准确率越高越好，log loss 越低越好。** 非 Dashboard 预测入口使用 60% 概率门槛：`max(p, 1-p) >= 0.60` 时输出获胜队伍，否则保留概率、将获胜队伍留空并标记 `abstain`。不删除训练样本。

### 测试集结果

| 模型 | 全场准确率 | 全场 log loss | 筛选后准确率 | 覆盖率 |
|---|---:|---:|---:|---:|
| 增强逻辑回归 | 62.76% | 0.63324 | 71.25% | 51.23% |
| KNN | 63.27% | 0.63819 | 70.19% | 53.45% |
| 随机森林（41 特征） | 62.95% | 0.63929 | 71.06% | 49.61% |
| LightGBM（增强特征） | 62.76% | 0.63859 | 70.67% | 53.22% |
| MLP | 62.85% | 0.63502 | 72.90% | 46.32% |
| 孪生 LSTM（CPU 重训） | 62.20% | 0.63287 | 70.76% | 53.22% |
| 增强逻辑回归 + LSTM（各 50%） | 62.67% | 0.63173 | 71.36% | 51.60% |
| LSTM + MLP + 增强逻辑回归 + 随机森林（各 25%） | 62.81% | 0.63334 | 72.14% | 49.05% |

筛选后成绩只针对保留的比赛，不能替代全场成绩。该测试集此前已被查看，以上结果属于既有数据上的复现与探索性比较，不能作为新的独立盲测或未来准确率保证。

完整 21 个配置及历史实验结果见[全模型汇总](ai_docs/reports/ALL_MODELS_RESULTS.md)，原始逐场概率和指标保存在 `reports/`。

## 环境安装

当前运行基线：**Windows x64、Python 3.12.14、scikit-learn 1.10.0、CPU PyTorch 2.9.1**。项目只维护根目录的一份 `requirements.txt`，覆盖模型训练、评估、测试和绘图。无需 GPU。历史 GPU 训练环境与本次 CPU 环境不同，LSTM 的历史成绩与本次重训成绩分别保存。

在项目根目录运行：

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\Activate.ps1
```

以下命令均在项目根目录、已安装依赖的环境中执行。

## 使用方法

### 1. 查看 Dashboard

直接用浏览器打开 [dashboard/index.html](dashboard/index.html)，无需启动服务。Dashboard **直接展示原始预测概率，不执行 60% 门槛**。

页面使用 2026-11-26 的赛事对阵快照；预测基准日为 2026-11-24，历史数据截至 2026-10-31。它不是实时赛程服务，不自动更新比赛。对阵配置位于 `dashboard/event.json`，更新配置后可重新生成展示数据：

```powershell
python -B -m scripts.apps.build_singapore_dashboard
```

### 2. 核验与预测

```powershell
# 核验冻结 随机森林（31 特征）/增强逻辑回归 的数据、权重及已发布结果
python -B -m scripts.training.train_release_models verify

# 使用冻结 增强逻辑回归 预测一场比赛
python -B -m scripts.apps.predict_matchup "Team Falcons" "TYLOO" --model logistic_regression_enhanced

# 重建默认五模型权重并评估
python -B -m scripts.evaluation.evaluate_confidence

# 默认五模型逐一输出预测；不是五模型融合
python -B -m scripts.apps.predict_matchup "Team Falcons" "TYLOO" --model all

# 批量输入须为符合 clean_v2 特征格式的赛前 CSV，不要求赛果标签
python -B -m scripts.apps.predict_confidence --input features.csv --model all --out predictions.csv
```

主模型保存在 `models/<模型名称>/`，12 个对照/消融模型保存在 `models/baselines/<模型名称>/`；`models/index.csv` 的 `directory` 列给出每个模型的实际位置。各目录包含权重、验证集和测试集指标 `metrics.csv`、数据来源 `metadata.json`；融合模型保存 `recipe.json`，记录参与模型和权重。完整列表见 [models/index.csv](models/index.csv)。逐场预测的来源路径记录在各模型的 `metadata.json` 中。

18 个表格模型使用 `model.joblib`，本次重训的孪生 LSTM 使用 `models/lstm/model.pt`。模型文件可随项目交付；若未取得权重，可按下方命令重建。重新生成指标索引使用 `python -B -m scripts.reporting.export_model_catalog`。

### 3. 完整模型比较与融合

```powershell
# 18 个原有模型/变体
python -B -m scripts.evaluation.evaluate_confidence --all-variants

# 按历史锁定配置重训 LSTM，并评估其 60% 门槛和 增强逻辑回归/LSTM 融合
python -B -m scripts.evaluation.evaluate_lstm_confidence --out reports/lstm_confidence_repro

# 使用已有默认五模型与 LSTM 逐场结果，评估四模型等权融合
python -B -m scripts.evaluation.evaluate_four_model_fusion --out reports/four_model_fusion_repro
```

两个独立实验命令要求新的或空的输出目录，避免覆盖已有结果。本项目保存的四模型融合使用 `reports/confidence_primary/predictions.csv` 与 `reports/lstm_confidence/predictions.csv`；重新指定 LSTM 输出目录不会自动更换四模型融合的数据源。

数值结果写入指定的 `reports/` 子目录，文字报告统一写入对应的 `ai_docs/reports/` 子目录。LSTM 的新重训权重默认写入 `models/lstm/runs/<输出目录名>/model.pt`，也可通过 `--model-out` 指定新的保存路径；已有文件不会被覆盖。本次已保存的重训权重是 `models/lstm/model.pt`，历史选参训练入口使用单独的 `models/lstm/selected_training.pt`。

### 4. 运行测试

```powershell
python -B -m unittest discover -s tests
```

测试覆盖时间隔离、特征对齐、概率互补、置信度边界、序列与融合逻辑，以及 Dashboard 对低概率结果的展示。

## 文件结构

```text
MLproject/
├── README.md                 项目正式说明与运行入口
├── requirements.txt          唯一项目依赖清单
├── scripts/                  特征、训练、预测及评估代码（一次性实验在 experiments/）
├── tests/                    自动测试
├── data/                     原始与处理后数据、划分和指纹（清洗在 cleaning/，下载在 acquisition/）
├── models/                   主模型权重、指标、来源及融合配方（对照模型在 baselines/）
├── reports/                  CSV/JSON 指标、逐场预测、图表及实验记录
├── dashboard/                离线页面、对阵配置和队徽
├── ai_docs/                  生成的说明文档、评估报告与学习手册
└── presentation/            演示材料
```

生成文档从 [ai_docs/README.md](ai_docs/README.md) 查阅。历史模型实现已迁入 `scripts/model_families/`，相关选参和预测记录保存在 `reports/model_experiments/`；不在主流程中的一次性实验脚本放在 `scripts/experiments/`，用 `python -B -m scripts.experiments.<脚本名>` 运行。已有 PPT 及课程原始要求文件保持原位。本地虚拟环境、第三方下载和本机备份不随项目交付。

## 数据来源与使用范围

主数据来自 Kaggle 的 Counter-Strike Pro Matches，原始比赛信息抓取自 HLTV。来源记录及清洗说明见[数据说明](ai_docs/data/processed/clean_v2/README.md)；参考项目说明见[参考资料](ai_docs/references/README.md)。清洗与建表代码位于 `data/cleaning/`，可用 `python -B -m data.cleaning.build_clean_match_dataset` 从冻结的 v9 快照重建 clean_v2。本项目用于课程学习与实验分析，不将预测概率视为比赛结果保证。
