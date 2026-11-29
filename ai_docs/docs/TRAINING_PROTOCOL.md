# 神经网络与融合 / 概率校准评估 接手说明

接手后先在项目根目录运行 `python -B -m scripts.train_release_models verify`。如缺少模型权重，运行 `python -B -m scripts.train_release_models train` 重建；安装环境见[项目首页](../../README.md)。这两个命令只读训练和开发验证特征，不需要第三方仓库。

| 需要什么 | 文件或接口 |
|---|---|
| 正式权重 | [随机森林（31 特征）](../../models/random_forest_31/model.joblib)、[增强逻辑回归](../../models/logistic_regression_enhanced/model.joblib) |
| 已清洗的赛前特征 | [train](../../data/processed/clean_v2/logistic_regression_enhanced/train.csv)、[val](../../data/processed/clean_v2/logistic_regression_enhanced/val.csv)、[指纹清单](../../data/processed/clean_v2/manifest.json) |
| 训练期留出概率（OOF） | [随机森林（31 特征）](../../reports/release/random_forest_31_oof.csv)、[增强逻辑回归](../../reports/release/logistic_regression_enhanced_oof.csv)，每个模型覆盖同一批 6,185 场 |
| 开发验证概率 | [随机森林（31 特征）](../../reports/release/random_forest_31_val.csv)、[增强逻辑回归](../../reports/release/logistic_regression_enhanced_val.csv)，每个模型 1,968 场 |
| 实现与成绩 | [固定训练及推理](../../scripts/train_release_models.py)、[特征生成](../../scripts/build_clean_match_dataset.py)、[指标](../../reports/release/metrics.json) |

**脚本怎么找。** 从仓库根目录运行命令。前两项是日常入口，中间四项由入口调用，最后三项可按需单独运行。

| 脚本 | 用途 |
|---|---|
| [train_release_models.py](../../scripts/train_release_models.py) | `train` 重训两版正式模型；`verify` 核对已有模型和预测。 |
| [build_clean_match_dataset.py](../../scripts/build_clean_match_dataset.py) | 从 v9 重建 clean_v2 比赛、地图及特征表。 |
| [basic_team_features.py](../../scripts/basic_team_features.py) | 计算队伍的 Elo、近期状态、休息天数；随机森林（31 特征） 和 增强逻辑回归 共用。 |
| [roster_and_map_features.py](../../scripts/roster_and_map_features.py) | 计算 增强逻辑回归 的阵容稳定性、选手表现、地图池与历史交手特征。 |
| [team_and_opponent_strength.py](../../scripts/team_and_opponent_strength.py) | 从历史赛程估计双方队伍、阵容与对手的实力差。 |
| [match_splits_and_metrics.py](../../scripts/match_splits_and_metrics.py) | 固定时间切分、生成训练折、校验预测格式并计算指标。 |
| [evaluate_elo_baseline.py](../../scripts/evaluate_elo_baseline.py) | 评估独立 Elo 对照，默认只评开发验证集。 |
| [profile_raw_match_data.py](../../scripts/profile_raw_match_data.py) | 查看原始比赛数据的规模、覆盖率和质量问题。 |
| [download_reference_projects.py](../../scripts/download_reference_projects.py) | 下载第三方参考项目；训练正式模型时无需运行。 |

**切分与防泄漏。** UTC 日期固定：训练至 2025-09-30（7,260 场）；开发验证 2025-10-01 至 2026-03-31（1,968 场）；最终测试 2026-04-01 至 2026-10-31（2,159 场）。先按原始比赛划分，每个训练折只翻转拟合侧。五折按天向前，拟合与留出间隔 30 天；最早的比赛只用于拟合，因此 OOF 不覆盖全部训练场次。所有历史特征都要等当天全部比赛结束后更新。测试期未生成正式模型预测。早期 Elo 基线曾在测试期做过探查，须在最终报告说明。

**预测接口。** 每一行是原始队伍方向的一场比赛：`match_id,y_true,p_team1,model`。按 `match_id` 对齐，不按文件位置拼接；`p_team1 > 0.5` 判队一胜。逐场计算二分类自然对数损失再取均值，准确率使用全部比赛。需要给新数据打分时，把与 clean_v2 同结构的赛前特征传给 `predict`，不需要胜负标签：

```python
import joblib
from scripts.train_release_models import predict
bundle = joblib.load('models/logistic_regression_enhanced/model.joblib')
p_team1 = predict(bundle, prematch_rows)  # 每行一场，按输入顺序返回
```

**神经网络与融合 从哪里开始。** 新模型输出同格式 OOF 和验证预测，与冻结的 增强逻辑回归 做逐场比较。融合权重只在此前时间折的留出预测上学习，在更晚一折评估；不能在全体 OOF 上拟合后又用同一批行报融合成绩。历史五折也用来选择过 增强逻辑回归 超参数，严格评估新选参流程时应在拟合侧内层选择。MLP、孪生 LSTM 等新尝试不覆盖本次发布文件。

**历史融合实验。** [实验记录](../../reports/model_experiments) 保留两轮融合的选参结果、指标和逐场预测；模型实现位于 `scripts/model_families/`。第二轮预先选中的「增强逻辑回归 + 仅选手模型」在开发验证为 63.72% / 0.633215，损失差异区间跨零，仍是候选。历史实验的独立权重和外部数据库未全部包含在当前交付中，不能直接把当前发布权重替代进去复现。当前模型使用根目录 README 的训练和评估入口；历史实验记录用于说明原始比较过程。

**MLP 已落地（神经网络与融合 的第一个神经模型）。** 复用 增强逻辑回归 的 `design()` 41 列与时间折，只换分类器：`python -B -m scripts.train_mlp train` 在 OOF 上选 4 个候选、再用完整训练集重训，`verify` 核对 val 预测。结果在 [reports/neural_models/MLP.md](../reports/neural_models/MLP.md)：val 63.47% / 0.6362，比冻结 增强逻辑回归 差 0.0024（95% CI [-0.00003, +0.00467]）。**超参必须在 `alpha` 10 量级**，否则 OOF log loss 会烂到 0.80 以上。权重不进仓库（`.gitignore` 只放行正式 随机森林（31 特征）/增强逻辑回归）。

**孪生 LSTM 与融合已落地。** 当前环境使用 Python 3.13.3 与根目录 `requirements.txt`（PyTorch 2.9.1 CPU）；历史 GPU 训练环境另见交接记录。LSTM 只用更早比赛日的历史，不用本场名单（名单完整度与胜负相关，疑为赛后补录）。融合配方 `logistic_regression_enhanced+lstm/mean` 在评测前锁定；最终测试已评一次，融合 log loss 比 增强逻辑回归 低 0.00127，区间跨零，主模型仍为 增强逻辑回归。细节见[神经网络与融合 交接](LSTM_FUSION.md)。

**概率校准评估 从哪里开始。** 锁定候选和校准方法后，比较准确率、log loss、Brier，按赛事等级与置信度报告场次、覆盖率和按比赛日重采样的置信区间。开发验证期已被反复查看，若用它拟合校准器，不能再把同一批比赛当作独立评估。最终方案确定后再统一评估测试集；70% 目标按全场计算，选择性预测单列。
