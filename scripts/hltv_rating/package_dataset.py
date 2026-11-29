"""Assemble the shareable Rating 3.0 dataset from the local scrape.

Copies the derived table (not the raw HTML) into data/processed/hltv_rating_v1/ with a manifest
that pins row counts, sha256 and the model-side coverage numbers.

Usage: python -B -m scripts.hltv_rating.package_dataset
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'temp/hltv_bulk'
OUT = ROOT / 'data/processed/hltv_rating_v1'
VERSION = 'hltv-rating3-v1'


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rating = json.loads((SRC / 'rating.json').read_text(encoding='utf-8'))
    coverage = json.loads((SRC / 'queue/coverage.json').read_text(encoding='utf-8'))
    order = json.loads((SRC / 'queue/order_report.json').read_text(encoding='utf-8'))

    shutil.copy2(SRC / 'rating.csv', OUT / 'rating.csv')
    (OUT / 'coverage.json').write_text(json.dumps(coverage, indent=1), encoding='utf-8')
    (OUT / 'queue_order.json').write_text(json.dumps(order, indent=1), encoding='utf-8')

    manifest = dict(
        version=VERSION,
        table='rating.csv',
        columns=['mapstats_id', 'team', 'nickname', 'hltv_player_id', 'rating', 'rating_version'],
        rows=len(rating['rows']),
        pages=len({r['mapstats_id'] for r in rating['rows']}),
        players_per_page=round(len(rating['rows']) / max(1, len({r['mapstats_id'] for r in rating['rows']})), 2),
        missing_rating_values=sum(r['rating'] is None for r in rating['rows']),
        rating_versions=rating['coverage']['rating_versions'],
        rating_min=rating['coverage']['min'],
        rating_max=rating['coverage']['max'],
        rating_mean=rating['coverage']['mean'],
        files={name: dict(sha256=sha256(OUT / name), bytes=(OUT / name).stat().st_size)
               for name in ('rating.csv', 'coverage.json', 'queue_order.json')},
        source=dict(
            site='https://www.hltv.org/stats/matches/mapstatsid/<id>',
            page_kind='per-map scoreboard (totalstats tables)',
            captured_by='user Chrome session, page DOM saved locally; no filtered /stats query routes used',
            captured_note='capture time is local file mtime, not HLTV publication time'),
        coverage=dict(by_split=coverage['completion'], candidate_by_split=coverage['candidate_by_split'],
                      captured_by_split=coverage['captured_by_split']),
        excluded='raw mapstats HTML (~2.1 GB) stays in temp/ and is not committed',
        not_included=['headshot_kills (separate metric_history pipeline)', 'saves', 'utility damage'],
    )
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('version', 'rows', 'pages', 'missing_rating_values')}, indent=1))
    print(json.dumps(manifest['coverage']['by_split'], indent=1))


if __name__ == '__main__':
    main()
