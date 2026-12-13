# HLTV rating 抓取工具

这组脚本负责把 HLTV 逐图统计页里的 **Rating 3.0** 补进本地数据集。原始 HTML 与抽取结果都留在 `temp/`（已被 `.gitignore` 排除），这里只放可复用的代码。

**抓取链路**

- `bridge.py`：本地桥（默认 8767），浏览器 `POST /save?id=<mapstats_id>` 落盘到 `temp/hltv_bulk/mapstats_<id>.html`。拒绝 2 万字节以下的页面、无 `stats-table` 的页面、以及带 `challenge-platform` 脚本标签的挑战页；带 `Access-Control-Allow-Private-Network: true`，否则 Chrome 会以私有网络策略拦掉页面到本地端口的请求。
- 浏览器侧循环脚本在 `temp/hltv_bulk/resume_runner.js`（单行，贴进 Browser MCP 的 `eval` 即可续跑，已存在的页面自动跳过）。

**队列规划**

- `plan_queue.py`：按 `SPLITS`（`warmup_history / inner_train / early_stop / val`，与已冻结的序列切分口径一致）排队——只保留 `day < 2026-04-01`，并按日期升序。原因是选手指标是生涯累计（`sum(rating*rounds)/sum(rounds)`），越早的图影响越多后续行；序列输入是 `SEQ_LEN = 20` 按场次截取，不是 90 天窗口。
- 日期一律取自 `temp/hltv_bulk/checkpoint/match_parse_cache.jsonl` 的 `series.day`，不推算。

**数据抽取与验收**

- `extract_rating.py`：扫 `temp/hltv_bulk` 与 `temp/hltv_verified`，输出 `rating.json` / `rating.csv`，字段 `mapstats_id / team / nickname / hltv_player_id / rating / rating_version`。
- `coverage.py`：按 config 的 `inner_train / early_stop / val` 统计候选页完成度，输出 `temp/hltv_bulk/queue/coverage.json`。
- `sanitize_cloudflare_pages.py`：Cloudflare 会往正常页面注入 `<script src=".../cdn-cgi/challenge-platform/...">`，项目解析器见标签即判为挑战页。脚本只删这一类标签，再用真解析器逐张复验（必须 10 名选手、比分合法），原件备份在 `temp/hltv_bulk/_pre_sanitize/`。
- `normalize_line_endings.py`：`temp/hltv_verified` 的页面曾被按 CRLF 重存，导致 `capture_manifest.json` 的 sha256 全部对不上；归一化回 LF 后 6 个哈希精确复现。

**注意**

- 抓取速率由浏览器侧自适应控制（成功提速、403 降速并冷却），不要用固定高频；HLTV 的 `/stats*?*startDate*`、`*endDate*`、`*maps*` 路由在 `robots.txt` 里是 Disallow，本组脚本不碰。
- 数据只用于本课程科研，留在本地 `temp/`，不入库。
