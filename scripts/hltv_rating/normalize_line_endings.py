"""Restore LF line endings in temp/hltv_verified so the recorded sha256 values verify again.

Only files whose CRLF->LF bytes hash to the manifest value are rewritten; anything else is
reported and left alone. Originals are copied to temp/hltv_verified/_crlf_backup/.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'temp/hltv_verified'
BACKUP = FOLDER / '_crlf_backup'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    manifest = json.loads((FOLDER / 'capture_manifest.json').read_text(encoding='utf-8-sig'))
    BACKUP.mkdir(exist_ok=True)
    fixed, already, failed = [], [], []
    for e in manifest['files']:
        p = FOLDER / e['file']
        raw = p.read_bytes()
        if sha(raw) == e['sha256']:
            already.append(e['file'])
            continue
        lf = raw.replace(b'\r\n', b'\n')
        if sha(lf) != e['sha256']:
            failed.append([e['file'], 'content differs beyond line endings'])
            continue
        if not (BACKUP / p.name).exists():
            shutil.copy2(p, BACKUP / p.name)
        p.write_bytes(lf)
        fixed.append(dict(file=e['file'], bytes_before=len(raw), bytes_after=len(lf)))
    print(json.dumps(dict(fixed=fixed, already_ok=already, failed=failed), indent=1))


if __name__ == '__main__':
    sys.exit(main())
