"""Rating-only extraction from every saved mapstats page.

One row per (mapstats_id, hltv_player_id) with the Rating 3.0 value as printed on the page.
No identity linking, no window logic, no estimates: if the cell is missing a non-numeric value
the row is recorded with rating=None and counted in the report.

Output: temp/hltv_bulk/rating.json   {coverage: {...}, rows: [...]}
        temp/hltv_bulk/rating.csv    same rows, flat
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bs4 import BeautifulSoup

BULK = ROOT / 'temp/hltv_bulk'
OUT = BULK / 'rating.json'
CSV = BULK / 'rating.csv'
PLAYER = re.compile(r'/stats/players/(\d+)/')
NUM = re.compile(r'\d+\.\d+')


def rows_for_page(path):
    ident = int(path.stem.split('_', 1)[1])
    soup = BeautifulSoup(path.read_text(encoding='utf-8', errors='replace'), 'html.parser')
    tables = [t for t in soup.select('table.stats-table') if 'totalstats' in t.get('class', ())]
    if len(tables) != 2:
        return [], 'not two totalstats tables'
    version = None
    out = []
    for t in tables:
        head = t.select_one('thead th.st-rating .ratingDesc')
        if head:
            version = head.get_text(' ', strip=True)
        team_th = t.select_one('thead th.st-teamname')
        team = team_th.get_text(' ', strip=True) if team_th else None
        for tr in t.select('tbody tr'):
            a = tr.select_one('td.st-player a')
            if not a:
                continue
            pid = PLAYER.search(a.get('href', ''))
            raw = tr.select_one('td.st-rating')
            val = NUM.search(raw.get_text(' ', strip=True)) if raw else None
            out.append(dict(mapstats_id=ident, team=team, nickname=a.get_text(' ', strip=True),
                            hltv_player_id=int(pid[1]) if pid else None,
                            rating=float(val[0]) if val else None,
                            rating_version=version))
    return out, None


def main():
    rows, bad = [], []
    folders = [BULK, ROOT / 'temp/hltv_verified']
    for folder in folders:
        for p in sorted(folder.glob('mapstats_*.html')):
            got, why = rows_for_page(p)
            if why:
                bad.append([p.name, why])
                continue
            rows.extend(got)
    by_version = Counter(r['rating_version'] for r in rows)
    missing = sum(r['rating'] is None for r in rows)
    vals = [r['rating'] for r in rows if r['rating'] is not None]
    coverage = dict(pages=len({r['mapstats_id'] for r in rows}), rows=len(rows),
                    players_per_page=round(len(rows) / max(1, len({r['mapstats_id'] for r in rows})), 2),
                    missing_values=missing, rating_versions=dict(by_version),
                    min=min(vals) if vals else None, max=max(vals) if vals else None,
                    mean=round(sum(vals) / len(vals), 4) if vals else None, bad_pages=bad[:5])
    OUT.write_text(json.dumps(dict(coverage=coverage, rows=rows), indent=1), encoding='utf-8')
    with CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['mapstats_id', 'team', 'nickname', 'hltv_player_id', 'rating', 'rating_version'])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(coverage, indent=1))
    if rows:
        print('sample:', json.dumps(rows[0], ensure_ascii=False))


if __name__ == '__main__':
    main()
