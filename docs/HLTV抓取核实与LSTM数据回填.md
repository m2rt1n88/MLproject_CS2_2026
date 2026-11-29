# HLTV 页面抓取核实与 LSTM 数据回填

这一轮要回答两个问题：**浏览器抓到的页面是不是完整**，以及**为什么之前存下来的页面大量被判为不可用**。结论先说：DOM 是完整的，问题出在三个抓取侧的细节上。

## 核实结论

- **浏览器 DOM 是完整的。**
  对同一张地图页（`mapstatsid/224871`）逐项比对：DOM 长度 552,720 字符、`st-kills` 72 处、`st-player` 30 处，与早期用"另存为"得到的 555KB 页面完全一致。
  用项目自带解析器 `offline_mapstats.parse_mapstats()` 实测：10 名选手、双方队名与比分（100 Thieves 13 : 8 magic）、地图 `inferno`、时间 `2026-03-31T14:00:00Z`、Rating 3.0 全部取到。
- **抓取链路的瓶颈不在 DOM，而在三处工程细节**，下面逐条列出。修复后新抓的 5 张页面 5/5 解析通过，队伍、比分、爆头合计都合理。

**坑一：裸 ID 的 URL 返回 400**
`/stats/matches/mapstatsid/224885/` 直接 400。必须带 slug；抓取时用占位 slug `/stats/matches/mapstatsid/<id>/x`，HLTV 会 301 到 canonical 地址，`fetch` 自动跟随，返回 200 与完整页面。

**坑二：Cloudflare 注入的 loader 脚本让整页被判成"挑战页"**
Cloudflare 会在**正常页面**里注入一段 inline JS（`/cdn-cgi/challenge-platform/scripts/precursor/main.js`），而 `offline_mapstats.soup_of()` 只要看到 `script[src*="/cdn-cgi/challenge-platform/"]` 就直接 `raise Blocked('challenge page')`。
实测 `temp/hltv_bulk` 里 95 张页面中 **70 张因此被拒**——它们其实是完整页面，只是带了这枚 `<script src=...>` 标签。
处理方式：只删这一类 `<script>` 标签，然后用真解析器逐张复验（必须 10 名选手、比分合法）。70 张全部通过，原件备份在 `temp/hltv_bulk/_pre_sanitize/`，改动清单在 `temp/hltv_bulk/sanitize_record.json`。

**坑三：1.2 秒一页会触发 429**
首轮 1.2s/页跑到第 30 多张开始连续 429。改成 3 秒/页 + 429 指数退避（20s/40s/60s，连续 3 次则整段停 120s），之后 0 失败。

**顺带修掉的一处存量不一致**
`temp/hltv_verified/capture_manifest.json` 里 6 个文件的 sha256 全部对不上。原因是这批文件后来被按 CRLF 重新保存过（`\r\n` 173 处），而清单记的是 LF 字节的哈希。把行尾归一化回 LF 后，6 个哈希全部精确复现，清单无需改动。原件在 `temp/hltv_verified/_crlf_backup/`。

## 数据落点

抓取到的页面和加工产物全部在 `temp/`（已被 `.gitignore` 排除，不会进公开仓库）：

- `temp/hltv_bulk/mapstats_<id>.html`：逐图统计页原始 DOM，解析器的输入
- `temp/hltv_bulk/queue/all.txt`：待抓队列（按补数收益排序，共 4,211 张）
- `temp/browser_headshots/run_v3/metric_history.json`：导入后的选手逐图指标历史
- `temp/browser_headshots/run_v3/import_report.json`：验收计数与文件哈希

`run_v3` 的导入结果：`headshot_kills` 1,546 行、已验收逐图记分板 177 条、多来源合并 38 条，`series_linked 59 / 73`。

## 抓取与续跑

页面抓取由 `temp/hltv_bridge2.py`（本地 8767 端口）配合 Chrome 里的循环脚本完成，循环体在 `temp/hltv_bulk/resume_runner.js`。

- **重启桥**：`.venv\m3\Scripts\python.exe -u temp\hltv_bridge2.py --port 8767`
- **续跑**：把 `resume_runner.js` 的内容贴进 `browser` 工具的 `eval`，队列会重新从桥上取，已存在的页面自动跳过，可反复重启。
- **看进度**：`eval "() => JSON.stringify({done: window.__sc.done.length, fail: window.__sc.fail.length, delay: window.__sc.delay})"`
- **注意**：循环跑在标签页里，关掉标签页或导航到别的站点会中断；中断后重新粘一次即可，不会重复抓。

## 第二条线：救援与道具伤害

**逐图页面里实际有的列**（以 `mapstats_217664.html` 的 `thead` 为准）

- 队伍名、`Op. K-D`（首杀:首死）、`Op. eK-eD`、`MKs`（两杀以上回合数）、`KAST`、`eKAST`、`1vsX`（残局获胜数）、`K (hs)`、`eK (hs)`、`A (f)`（助攻含闪光）、`D (t)`（死亡含被换）、`eD (t)`、`ADR`、`eADR`、`Swing`（回合胜率摆动）、`Rating 3.0`

**已额外提取**（`temp/extract_extra_stats.py` → `temp/hltv_bulk/extra_stats.json`）

- 494 张页面 / 4,940 条选手-地图记录，`opening_kills`、`multikill_rounds`、`clutches_1vsx`、`round_swing_pct` 四项覆盖率都是 **100%**
- 这些列原本被 `parse_scoreboard()` 丢掉（它只留 kills/hs/deaths/traded/assists/flash/adr/kast/rating），零额外请求就能补回来

**救援：HLTV 没有**

- `saved by teammate` / `saved teammates` / `saves` 在 5 类页面里都是 **0 命中**：地图页、比赛页、`performance` 视图、`economy` 视图、选手页（`/stats/players/<id>/<nick>` 与 `/stats/players/individual/<id>/<nick>`，4 组参数）
- 选手页连 `dmg` 都是 0 次命中，`grenade` 只出现在侧边栏链接

**道具伤害：只有 grenades 页有，但窗口路由被 robots 禁止**

- 列确实存在：`grenades_alltime.html` 表头为 `Player | Maps | SmoPR | MolPR | HEPR | GADR | GADRR | GK/24 | DPHE | Score`，1,732 行
- 但 `robots.txt` 明确写了 `Disallow: /stats*?*startDate*`、`Disallow: /stats*?*endDate*`、`Disallow: /stats*?*maps*`——正好是"按日期窗口 + 按地图"取 GADR 的唯一入口
- 剩下可合规访问的只有**全时段**页面：无日期/地图粒度，用来填赛前窗口会引入未来信息，项目已判 `REFUSE_AS_FILL`

**能继续做的两条路**

- 手动存一页窗口化 grenades（`/stats/players/grenades?startDate=...&endDate=...&maps=...&csVersion=CS2`）交给我，用 `grenade_windows.parse_windowed_page()` 验 provenance；这属于人工浏览，不是批量抓取
- 想要"每图每人"的救援与道具伤害，只有 demo 解析能同时给出，而 PLAN 里这条是明确不做的

**队列裁剪与排序（2026-11-29，按模型实际口径修正）**

模型的真实口径（`models/lstm_release/known_map_lstm_base_seed2026/config.json` 与 `known_map_recent/lstm/state.py`）：

- 划分：`inner_train` 2024-01-21~2025-07-31、`early_stop` 2025-08-01~2025-09-30、`val` 2025-10-01~2026-03-31；`dev_end_exclusive` 2026-04-01 之后的比赛不参与训练或评估
- 序列输入按**场数**取最近 20 张图（`SEQ_LEN = 20`），不是按天数
- 选手指标是**生涯累计**：`sum(rating*rounds)/sum(rounds)`、`sum(hs)/sum(kills)`，不是 90 天窗口；`reports/headshot_next/plan.json` 里的 90 天只是补数优先级统计，与训练口径无关

据此把队列改成**按日期升序**：生涯均值意味着越早的一张图能影响越多的后续行，越晚的影响越小。裁剪后：待抓 4,291 → 已存 1,493 → 保留 **2,046**、丢弃 767（≥2026-04-01）、无日期缺失；分桶 `inner_train` 1,562 / `early_stop` 142 / `val` 342，跨度 `2024-01-22 ~ 2026-03-31`。报告在 `temp/hltv_bulk/queue/order_report.json`。

已知缺口：候选计划里没有 2024-01-21 之前的图，而生涯累计会用到它们；若要补齐早期生涯值，需要另开一次索引发现步骤。

**限流对策**

不做 IP 轮换（403 由速率触发，换 IP 还要重过挑战，且属于绕过访问控制）。改用自适应限速：成功 12 次后 ×0.85 提速（下限 6s），遇 403 立即 ×1.6 降速并等 150s（上限 120s），累计 12 次 403 自动停机；所有请求带 12s 超时，避免请求挂住造成假死。

**完成情况（2026-11-29）**

队列 2,046 张全部抓完，`inner_train` / `early_stop` / `val` / `warmup_history` 四段候选页 **100%** 覆盖；`after_dev_end`（2026-04-01 之后）按口径丢弃，只抓了 19.2%（模型不评分，留着无用）。

- 原始页面：`temp/hltv_bulk/mapstats_*.html` 共 **3,543** 张（含此前历史抓取与 `temp/hltv_verified`）
- 抽取结果：`temp/hltv_bulk/rating.csv` / `rating.json`，**35,430 条**「选手×地图」，每页 10 人，缺值 **0**，全部 Rating **3.0**（范围 0.18–2.90）
- 覆盖率报告：`temp/hltv_bulk/queue/coverage.json`
- **入库副本**：`data/processed/hltv_rating_v1/`（`rating.csv` + `manifest.json` + `coverage.json` + `queue_order.json`），用 `python -B -m scripts.hltv_rating.package_dataset` 重新打包；原始 HTML 约 **2.1 GB** 留在 `temp/`，不入库

## 口径提醒

- 抓下来的只是**页面**，还不等于训练集。要进 LSTM 需要跑 `python -B -m known_map_v2_extended.browser_headshots --out temp/browser_headshots/run_v4`，产物才是 `metric_history.json`。
- 页面里带的是 Rating 3.0，不是 Rating 2.0；两者不能混列。
- `captured_utc` 取的是文件写入时间，不是 HLTV 的发布时间，不能当作"赛前快照已复原"的证据。
- 数据仅用于本课程科研用途，留在 `temp/` 与本地磁盘，不上传。
