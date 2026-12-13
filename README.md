# CS2 第二数据集：地图级扩展集与 HLTV Rating 3.0

本分支（`v2-dataset-expansion`）的产出是两份数据集和对应的抓取/回填工具。

第一数据集的清洗快照（`data/processed/clean_v2`、`data/processed/clean_v3`、`data/raw/players.csv`、`data/v9_manifest.json`）在这里只作为**扩展数据集的输入依赖**保留；第一数据集的模型、dashboard、课程资料只维护在 `main` 分支，不在本分支重复。

| 数据集 | 位置 | 规模 | 说明 |
|---|---|---:|---|
| 地图级扩展集（合并版，建议主用） | [known_map_v2_extended/data/bulk_with_headshots_v1](known_map_v2_extended/data/bulk_with_headshots_v1/README.md) | 12,615 图 / 6,150 系列 / 158 列 | Kaggle v2 冻结前缀 + `clean_v3` 追加段，含已验证的 Rating 3.0 与爆头历史 |
| HLTV Rating 3.0 逐选手逐图 | [data/processed/hltv_rating_v1](data/processed/hltv_rating_v1) | 35,430 行 / 3,543 页 | 每行一名选手在某一地图的 Rating 3.0，无缺值 |

## 目录

```
known_map_v2/            冻结 Kaggle v2 快照（maps.csv）+ 读表适配器，扩展集的输入
known_map_recent/        按 clean_v3 重建的时序特征、HLTV 历史补丁回填
known_map_v2_extended/   扩展集构建：browser_pilot_v1 / bulk_v1 / bulk_with_headshots_v1
scripts/hltv_rating/     Rating 3.0 采集队列、抽取、覆盖率与打包
data/processed/           clean_v2、clean_v3（输入）+ hltv_rating_v1（产出）
reports/hltv_*           回填与合并的核验记录
handoff/                 V2 交接文档
```

## 复现与验证

在项目根目录，用 Python 3.13 的项目环境执行（输出目录须不存在，避免覆盖已交付快照）：

```powershell
.\.venv\m1\python.exe -B -m known_map_v2_extended.build --out known_map_v2_extended/runs/rebuild
.\.venv\m1\python.exe -B -m unittest known_map_v2_extended.test_build known_map_v2_extended.test_backfill_plan known_map_v2_extended.test_offline_mapstats known_map_v2_extended.test_browser_headshots known_map_v2_extended.test_bulk_backfill tests.test_known_map_experiment known_map_recent.tests.test_hltv_backfill
```

`Rating 3.0` 那一份由 `scripts/hltv_rating` 从其播放列表生成，覆盖率、缺值与页面抓取口径见 `data/processed/hltv_rating_v1/manifest.json`；原始 HTML 不入库。地图级扩展集的缺失列、来源与限制见各 `README.md`。

## 数据来源与许可

- 基础数据：Kaggle · Counter-Strike Pro Matches（CC BY-SA 4.0，原始抓取自 HLTV）。
- Rating 3.0：HLTV 公开逐图计分板（`/stats/matches/mapstatsid/<id>`），逐页人工会话采集。
- 本项目仅用于课程学习，不用于任何商业用途或博彩场景。
