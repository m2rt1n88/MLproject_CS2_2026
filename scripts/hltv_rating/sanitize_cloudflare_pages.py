"""Repair saved mapstats pages that only fail because of Cloudflare's injected loader tag.

For every page `om.parse_mapstats` rejects as Blocked:
  1. strip `<script ... src=.../cdn-cgi/challenge-platform/...></script>` tags only;
  2. re-parse with the real parser and require a complete 5v5 scoreboard;
  3. keep the original bytes in temp/hltv_bulk/_pre_sanitize/ before overwriting.
Writes a JSON record so the edit is auditable.
"""
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from known_map_v2_extended import offline_mapstats as om

BULK = ROOT / 'temp/hltv_bulk'
BACKUP = BULK / '_pre_sanitize'
RECORD = ROOT / 'temp/hltv_bulk/sanitize_record.json'
TAG = re.compile(r'<script[^>]+src\s*=\s*["\'][^"\']*?/cdn-cgi/challenge-platform/[^"\']*["\'][^>]*>\s*</script>', re.I)


def main():
    BACKUP.mkdir(exist_ok=True)
    kept, fixed, skipped = [], [], []
    for p in sorted(BULK.glob('mapstats_*.html')):
        ident = int(p.stem.split('_', 1)[1])
        html = p.read_text(encoding='utf-8', errors='replace')
        if not TAG.search(html):
            continue
        try:
            om.parse_mapstats(html, ident)
            kept.append(ident)          # already accepted by the parser; leave untouched
            continue
        except om.Blocked:
            pass
        except Exception:
            skipped.append([ident, 'rejected for a non-cloudflare reason'])
            continue
        clean = TAG.sub('', html)
        try:
            rec = om.parse_mapstats(clean, ident)
        except Exception as exc:  # noqa: BLE001
            skipped.append([ident, f'still rejected: {type(exc).__name__}: {exc}'])
            continue
        if len(rec['players']) != 10:
            skipped.append([ident, 'not a 5v5 scoreboard'])
            continue
        if not BACKUP.joinpath(p.name).exists():
            shutil.copy2(p, BACKUP / p.name)
        p.write_text(clean, encoding='utf-8')
        fixed.append(dict(id=ident, bytes_before=len(html), bytes_after=len(clean),
                          map=rec['map_name'], teams=[t['name'] for t in rec['teams']],
                          score=[t['score'] for t in rec['teams']],
                          players=len(rec['players']),
                          hs=sum(x['headshot_kills'] for x in rec['players']),
                          kills=sum(x['kills'] for x in rec['players'])))
    RECORD.write_text(json.dumps(dict(fixed=fixed, untouched_ok=kept, skipped=skipped), indent=1), encoding='utf-8')
    print(json.dumps(dict(fixed=len(fixed), untouched_ok=len(kept), skipped=len(skipped),
                          sample=fixed[:3], skip_sample=skipped[:3]), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
