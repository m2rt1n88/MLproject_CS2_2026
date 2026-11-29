# 目录整理对照

整理日期：2026-11-29。两套数据统一使用 data / scripts / models / reports / tests / docs。

| 原位置 | 新位置 |
|---|---|
| `data` | `large_dataset/data` |
| `scripts` | `large_dataset/scripts` |
| `models` | `large_dataset/models` |
| `reports` | `large_dataset/reports` |
| `tests` | `large_dataset/tests` |
| `dashboard` | `large_dataset/dashboard` |
| `requirements.txt` | `large_dataset/requirements.txt` |
| `README.md` | `large_dataset/README.md` |
| `docs/TRAINING_PROTOCOL.md` | `large_dataset/docs/TRAINING_PROTOCOL.md` |
| `PLAN.md` | `docs/PLAN.md` |
| `ML2026project.docx` | `docs/ML2026project.docx` |
| `CS2 Match Prediction.pptx` | `presentation/CS2 Match Prediction.pptx` |
| `output` | `presentation/work` |
| `known_map_v2` | `small_dataset/scripts/known_map_v2` |
| `known_map_v2/data` | `small_dataset/data` |
| `known_map_v2/models` | `small_dataset/models/benchmark` |
| `known_map_v2/reports` | `small_dataset/reports/benchmark` |
| `known_map_v2/tests` | `small_dataset/tests/benchmark` |
| `known_map_v2/README.md` | `small_dataset/docs/BENCHMARK.md` |
| `known_map_v2/requirements.txt` | `small_dataset/requirements.txt` |
| `known_map_v2/requirements-core.txt` | `small_dataset/requirements-core.txt` |
| `scripts/train_known_map_mlp.py` | `small_dataset/scripts/known_map_v2/mlp_experiment.py` |
| `tests/test_known_map_mlp.py` | `small_dataset/tests/test_known_map_mlp.py` |
| `reports/m3_known_map` | `small_dataset/reports/mlp` |
| `data/raw/victorpicinin-cs2-v2` | `small_dataset/data/raw/victorpicinin-cs2-v2` |
| `data/reference/victorpicinin-cs2-v2.json` | `small_dataset/data/reference/victorpicinin-cs2-v2.json` |
| `part1-conquer-ctrl-latest-2026-11-27/models` | `small_dataset/scripts/three_models` |
| `part1-conquer-ctrl-latest-2026-11-27/ablation` | `small_dataset/scripts/ablation` |
| `part1-conquer-ctrl-latest-2026-11-27/ablation/test_ablation.py` | `small_dataset/tests/test_ablation.py` |
| `part1-conquer-ctrl-latest-2026-11-27/data` | `archive/duplicate_small_data` |
| `part1-conquer-ctrl-latest-2026-11-27` | `archive/latest_small_notes` |
| `part1-conquer-ctrl-archive-2026-11-27` | `archive/part1_delivery` |
| `handoff` | `archive/handoff` |

## 保留规则

- 冻结数据、清单、权重和预测文件保持原字节。
- 活跃代码与文档按新目录修正；历史归档保留原结构。
- 两份小数据已逐字节比较相同，活跃代码统一读取 small_dataset/data。
- 原先的 23 份正式权重继续入库；环境、缓存、重复数据副本和压缩包仅本地保留。
- 两套依赖分别保留，统一入口维护已有模型使用的 Python 模块名称。
- 本次重新整理以撤销后的工作目录为准。撤销前未纳入 Git 的扩展交接包及部分补抓状态已不在目录中，现存扩展产物保留在本地。


## 整理后核验

- 大数据集 52 项、小数据集 18 项检查全部通过。
- M1/M2 发布权重与原预测复核通过；小数据集 21 份权重及 31 次切分的全部留出预测复核通过。
- 本次重做前的 552 个文件全部保留；原已跟踪的 340 个文件均有对应文件。
- 数据、权重、来源清单、逐场预测及其他成果文件字节未变；两份重复小数据副本不再重复入库。
- 活跃 Python 文件语法和本地 Markdown 链接检查通过。
