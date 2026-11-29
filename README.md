# CS2 比赛预测项目

两套数据采用相同层级：`data/` 数据、`scripts/` 代码、`models/` 权重、`reports/` 结果、`tests/` 检查、`docs/` 说明。

| 项目 | 规模与任务 | 入口 |
|---|---|---|
| 大数据集 | Ektarr v9；11,387 场比赛；整场比赛胜负预测 | [large_dataset](large_dataset/README.md) |
| 小数据集 | Victor Picinin v2；1,010 张地图、577 场系列赛；已知地图的离线预测 | [small_dataset](small_dataset/README.md) |
| 扩展实验 | 1,010 张原地图 + 11,605 张追加地图 | [extended_experiments](extended_experiments/README.md) |

大数据集的 `clean_v2` 与 `clean_v3` 是同源数据的清洗版本。小数据集缺少可靠的赛前特征快照，旧成绩只表示离线实验，不能当作真实赛前效果。

```text
large_dataset/         大数据集及 Dashboard
small_dataset/         小数据集
extended_experiments/  扩展和补抓实验（本地资料）
archive/               旧交付和重复副本
presentation/          PPT、模板、制作文件
docs/                  课程要求、项目计划、整理对照表
references/            第三方参考资料（本地下载）
.venv/                 本机环境
run.py                 统一运行入口
```

## 从仓库根目录运行

```powershell
python -B run.py large verify
python -B run.py large test
python -B run.py small verify
python -B run.py small test
```

使用各数据集要求的环境，两套依赖版本不同。本机可用 `.\.venv\m1\python.exe` 替换 `python`；小数据集入口会使用现有 `.venv/archotium-repro` 依赖。完整小数据集权重验证还需要原有 TabPFN 官方检查点。

`verify` 复核交付文件，`test` 执行检查。运行模块用 `python -B run.py large module scripts.<模块名>` 或 `python -B run.py small module known_map_v2.<模块名>`。入口自动切换到对应数据集目录，传入的相对文件路径也以该目录为基准。

迁移记录见[整理对照表](docs/DIRECTORY_LAYOUT.md)。历史归档保留原结构，不作为当前运行入口。
