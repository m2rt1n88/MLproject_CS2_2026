"""Coverage tracker for the rating dataset: how much of the LSTM-usable map set is filled.

Joins three facts:
  - candidate pages  : temp/browser_headshots/pending_mapstats.json (id -> series match_id)
  - series day       : temp/hltv_bulk/checkpoint/match_parse_cache.jsonl
  - what is on disk  : temp/hltv_bulk/mapstats_*.html (+ temp/hltv_verified)

Reports, per config split, how many candidate pages are captured and how many rating rows they yield.
Writes temp/hltv_bulk/queue/coverage.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BULK = ROOT / 'temp/hltv_bulk'
PENDING = ROOT / 'temp/browser_headshots/pending_mapstats.json'
CACHE = BULK / 'checkpoint/match_parse_cache.jsonl'
OUT = BULK / 'queue' / 'coverage.json'

SPLITS = [('warmup_history', None, '2024-01-21'), ('inner_train', '2024-01-21', '2025-07-31'),
          ('early_stop', '2025-08-01', '2025-09-30'), ('val', '2025-10-01', '2026-03-31')]
DEV_END = '2026-04-01'


def split_of(day):
    for name, lo, hi in SPLITS:
        if (lo is None or day >= lo) and day <= hi:
            return name
    return 'after_dev_end' if day >= DEV_END else 'unclassified'


def main():
    days = {}
    for line in CACHE.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        res = e.get('result') or {}
        if res.get('status') != 'ok':
            continue
        s = res.get('series') or {}
        if s.get('match_id') and s.get('day'):
            days[int(s['match_id'])] = s['day']

    saved = {int(p.stem.split('_', 1)[1]) for p in list(BULK.glob('mapstats_*.html'))
             + list((ROOT / 'temp/hltv_verified').glob('mapstats_*.html'))
             if p.stem.split('_', 1)[1].isdigit()}

    cand = json.loads(PENDING.read_text(encoding='utf-8'))
    per_split = Counter()
    done = Counter()
    for r in cand:
        day = days.get(int(r['match_id']))
        if day is None:
            per_split['undated'] += 1
            continue
        key = split_of(day)
        per_split[key] += 1
        if r['id'] in saved:
            done[key] += 1

    rating = json.loads((BULK / 'rating.json').read_text(encoding='utf-8'))
    rows = rating['rows']
    cov = rating['coverage']
    rows_by_page = Counter(r['mapstats_id'] for r in rows)

    report = dict(
        candidate_pages=len(cand), candidate_by_split=dict(per_split),
        captured_by_split={k: done.get(k, 0) for k in per_split},
        completion={k: round(100 * done.get(k, 0) / per_split[k], 1) for k in per_split},
        captured_pages_total=len(saved),
        rating_rows=len(rows), pages_with_rating=len(rows_by_page),
        rows_per_page_mean=round(len(rows) / max(1, len(rows_by_page)), 2),
        missing_rating_values=cov['missing_values'],
        rating_versions=cov['rating_versions'],
        pages_outside_candidate_set=len(saved - {r['id'] for r in cand}),
        note='candidate_by_split counts every plan candidate; after_dev_end pages are never scored by the model',
    )
    OUT.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
