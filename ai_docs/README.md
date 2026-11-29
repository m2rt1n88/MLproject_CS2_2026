# 生成文档与学习材料

本目录集中保存项目中生成或辅助整理的说明文档、评估报告、交接材料及学习手册。项目的正式安装和使用说明见[根目录 README](../README.md)。PPT 与课程原始要求文件保持原位。

## 主要入口

- [模型目录与文件说明](docs/MODEL_DIRECTORY.md)
- [全部模型准确率与损失](reports/ALL_MODELS_RESULTS.md)
- [四模型融合结果](reports/four_model_fusion/README.md)
- [LSTM 重训与置信度评估](reports/lstm_confidence/README.md)
- [完整评估索引](reports/README.md)
- [训练协议](docs/TRAINING_PROTOCOL.md)
- [LSTM 与融合交接](docs/LSTM_FUSION.md)
- [学习材料入口](part1-conquer-ctrl/README.md)
- [四模型学习手册](part1-conquer-ctrl/06-models/models-study-guide.docx)
- [项目计划（历史）](PLAN.md)

## 组织方式

子目录保留文档原有分类。`reports/` 是文字报告，原始 CSV/JSON 和图表仍保存在项目根目录的 `reports/`；文档链接已指向对应文件。`data/` 保存数据说明，`docs/` 保存协议和交接，`part1-conquer-ctrl/` 保存学习材料，`reports/model_experiments/` 保存历史实验说明，`archive/` 保存备份说明。

历史文档保留当时的实验结论与环境记录，不能代替当前运行说明；统一安装方式以根目录 `requirements.txt` 和 README 为准。备份 ZIP 内的原始文档保持原样，以便恢复。

报告生成脚本通过 `scripts/documentation.py` 将新的 Markdown 写入本目录，并重定位图片和数据链接。
