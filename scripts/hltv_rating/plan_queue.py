"""Rebuild the fetch queue around how the LSTM actually consumes the metrics.

Two corrections over the previous queue:

1. Window: keep `day < 2026-04-01` (config `dev_end_exclusive`), everything later is never scored.
2. Order: the old order came from `reports/headshot_next/plan.json`, which ranks pages by 90-day-window
   completions. The model does not use a 90-day window: `state.py` keeps career-long rates
   (sum(rating*rounds)/sum(rounds), sum(hs)/sum(kills)) and a 20-map sequence (`SEQ_LEN = 20`).
   A career mean means an *early* map informs every later row, a late map informs almost none, so the
   queue is re-sorted chronologically ascending.

Buckets are reported per config split so partial completion can be reasoned about.
Writes temp/hltv_bulk/queue/all.txt, chunk_*.txt, order_report.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PENDING = ROOT / 'temp/browser_headshots/pending_mapstats.json'
CACHE = ROOT / 'temp/hltv_bulk/checkpoint/match_parse_cache.jsonl'
BULK = ROOT / 'temp/hltv_bulk'
QUEUE = BULK / 'queue'
CHUNK = 400

# Matches the frozen per-match split protocol; independent of the model directory location.
SPLITS = [('warmup_history', None, '2024-01-21'), ('inner_train', '2024-01-21', '2025-07-31'),
          ('early_stop', '2025-08-01', '2025-09-30'), ('val', '2025-10-01', '2026-03-31')]
DEV_END = '2026-04-01'


def split_of(day):
    for name, lo, hi in SPLITS:
        if (lo is None or day >= lo) and day <= hi:
            return name
    return 'out_of_range'


def series_days():
    out = {}
    for line in CACHE.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        res = e.get('result') or {}
        if res.get('status') != 'ok':
            continue
        s = res.get('series') or {}
        if s.get('match_id') and s.get('day'):
            out[int(s['match_id'])] = s['day']
    return out


def main():
    days = series_days()
    rows = json.loads(PENDING.read_text(encoding='utf-8'))
    saved = {int(p.stem.split('_', 1)[1]) for p in BULK.glob('mapstats_*.html')
             if p.stem.split('_', 1)[1].isdigit()}
    kept, dropped, undated = [], 0, 0
    for r in rows:
        if r['id'] in saved:
            continue
        day = days.get(int(r['match_id']))
        if day is None:
            undated += 1
            continue
        if day >= DEV_END:
            dropped += 1
            continue
        kept.append((r['id'], day, r['match_id']))
    kept.sort(key=lambda t: (t[1], t[2], t[0]))          # chronological, series-grouped
    ids = [i for i, _, _ in kept]
    QUEUE.mkdir(parents=True, exist_ok=True)
    for f in QUEUE.glob('chunk_*.txt'):
        f.unlink()
    for i in range(0, len(ids), CHUNK):
        (QUEUE / f'chunk_{i // CHUNK:03d}.txt').write_text(','.join(map(str, ids[i:i + CHUNK])), encoding='utf-8')
    (QUEUE / 'all.txt').write_text('\n'.join(map(str, ids)), encoding='utf-8')
    buckets = Counter(split_of(d) for _, d, _ in kept)
    by_year = Counter(d[:4] for _, d, _ in kept)
    report = dict(
        rule='chronological ascending; drop day >= dev_end_exclusive; career-cumulative metrics, SEQ_LEN=20 by maps',
        pending_rows=len(rows), already_saved=len(saved), kept=len(ids), dropped_after_dev_end=dropped,
        undated=undated, chunks=(len(ids) + CHUNK - 1) // CHUNK,
        by_split=dict(sorted(buckets.items())), by_year=dict(sorted(by_year.items())),
        first_day=kept[0][1] if kept else None, last_day=kept[-1][1] if kept else None,
        hours_at_12s=round(len(ids) * 12 / 3600, 2))
    (QUEUE / 'order_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
