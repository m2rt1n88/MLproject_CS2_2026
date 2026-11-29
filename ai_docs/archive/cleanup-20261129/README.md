# 2026-11-29 目录清理备份

本次只整理目录；当前数据、模型、预测脚本、Dashboard 和评估结果保持原内容。所有 ZIP 均逐文件校验 SHA-256 后才删除原目录。

| 备份 | 原内容 | 文件数 |
|---|---|---:|
| [large_dataset.zip](../../../archive/cleanup-20261129/large_dataset.zip) | 早期 M2 筛选、删除低置信度训练样本实验 | 22 |
| [small_dataset.zip](../../../archive/cleanup-20261129/small_dataset.zip) | 小数据集旧模型和复现实验日志 | 25 |
| [extended_experiments.zip](../../../archive/cleanup-20261129/extended_experiments.zip) | 已知地图扩展实验权重、外部数据与回填产物 | 185 |
| [part1-before-cleanup.zip](../../../archive/cleanup-20261129/part1-before-cleanup.zip) | 精简前的完整 Part 1 学习目录 | 34 |
| [previous-cleanup-records.zip](../../../archive/cleanup-20261129/previous-cleanup-records.zip) | 此前的目录整理记录、运行缓存和调试日志 | 7 |

## 保留与精简

- `archive/duplicate_small_data/` 保留：当前工作区没有内容完全相同的数据副本。
- `handoff/` 保留：LightGBM 和模型评估仍依赖其中代码及参数。
- 当前报告全部保留，包括历史 18 模型结果。
- Part 1 删除 21 个与主目录完全相同的副本，保留 13 个独有文件，修正入口和图片链接。

## 恢复

ZIP 内保留项目相对路径。请先解压到一个新的空文件夹，再按需要复制回项目，避免覆盖之后的修改。学习目录备份包含清理前的原始说明与文件。

[manifest.json](../../../archive/cleanup-20261129/manifest.json) 记录备份校验值、原文件清单、重复文件对应原件，以及受保护文件的清理前校验值。备份保存在本机项目内，不代表已经上传或提交到 Git。
