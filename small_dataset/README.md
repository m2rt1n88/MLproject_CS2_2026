# 小数据集：1,010 张地图

原始 Victor Picinin Kaggle v2 有 1,202 行；冻结训练表含 1,010 张完整地图，对应 577 场系列赛，日期为 2023-11-12 至 2024-01-20。任务是一张已知地图的胜负预测。

所有活跃代码共用 [data/maps.csv](data/maps.csv) 和[来源清单](data/manifest.json)。原有重复副本只在本地归档。

| 目录 | 内容 |
|---|---|
| `data/` | 冻结地图表、来源清单、原始数据 |
| `scripts/known_map_v2/` | 完整模型比较、预测、输入对比、MLP 实验 |
| `scripts/three_models/` | 朴素贝叶斯、逻辑回归、随机森林及共用处理 |
| `scripts/ablation/` | 固定逻辑回归的特征消融 |
| `models/benchmark/` | 交付的 21 份模型权重 |
| `reports/benchmark/` | 完整模型比较报告和逐图预测 |
| `reports/mlp/` | 单图 MLP 实验报告 |
| `reports/three_models/` | 三个模型运行后生成结果的位置 |
| `reports/ablation/` | 消融运行后生成结果的位置 |
| `tests/` | 数据、切分、模型、消融检查 |
| `docs/` | [完整模型比较说明](docs/BENCHMARK.md) |

本次整理没有重训模型或重新选择参数。尚未运行的输出目录在运行时创建。

## 从仓库根目录运行

```powershell
python -B run.py small verify
python -B run.py small test
python -B run.py small file scripts/three_models/train_three_models.py
python -B run.py small file scripts/ablation/run_ablation.py
python -B run.py small module known_map_v2 predict --model two_feature_logistic --input scripts/known_map_v2/examples/two_feature_input.csv
```

第三、四条命令会训练并生成结果，本次整理没有执行。单独运行模型时换成 `train_naive_bayes.py`、`train_logistic_regression.py` 或 `train_random_forest.py`。

核心依赖：`python -m pip install -r small_dataset/requirements-core.txt`。完整 TabPFN 复核还需 `requirements.txt` 和固定官方检查点。`--skip-tabpfn` 指向独立的 `models/no_tabpfn/` 与 `reports/no_tabpfn/` 运行，必须先生成完整产物；它不是忽略默认运行中的一个模型。

## 成绩的使用范围

日期留出是 790 张训练地图、220 张评估地图；消融只用训练期向前切分，两者成绩不能直接比较。原始特征没有可靠的赛前快照时间，后续交接曾记录原样本含目标图赛后统计的问题。旧成绩仅作为离线实验记录，不能作为真实赛前效果承诺。
