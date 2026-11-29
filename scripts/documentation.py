"""Keep generated prose in ai_docs while machine-readable results stay in place."""
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'ai_docs'
DOCUMENT_SUFFIXES = {'.md', '.docx', '.txt'}


def document_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT) or path.is_relative_to(DOCS):
        return path
    if path == ROOT/'README.md' or path.name == 'requirements.txt':
        return path
    return DOCS / path.relative_to(ROOT)


def relocate_links(text, source, destination):
    """Rebase local Markdown links, retaining remote URLs and same-page anchors."""
    source, destination = Path(source).resolve(), Path(destination).resolve()

    def replace(match):
        url = match.group(1)
        if url.startswith('#') or urlsplit(url).scheme or url.startswith('//'):
            return match.group(0)
        parts = urlsplit(url)
        target = (source.parent / unquote(parts.path)).resolve()
        if target.is_relative_to(ROOT) and not target.is_relative_to(DOCS):
            candidate = document_path(target)
            if (target.suffix.lower() in DOCUMENT_SUFFIXES and target.name != 'requirements.txt'
                    and (target.exists() or candidate.exists())):
                target = candidate
            elif candidate.is_dir() and not target.exists():
                target = candidate
        relative = Path(os.path.relpath(target, destination.parent)).as_posix()
        result = quote(relative, safe='/._-~')
        if parts.query:
            result += '?' + parts.query
        if parts.fragment:
            result += '#' + parts.fragment
        return '](' + result + ')'

    return re.sub(r'\]\(([^)\s]+)\)', replace, text)


def write_document(source, text):
    source = Path(source).resolve()
    destination = document_path(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(relocate_links(text, source, destination), encoding='utf8')
    return destination
