"""Scrape bridge v2: browser POSTs HTML -> temp/hltv_bulk/mapstats_ID.html (overwrite allowed).

POST /save?id=ID[&force=1]   body = raw HTML (challenge-platform <script> stripped by caller or here)
GET  /ping                   -> {"ok":true,"saved":N}
GET  /ids                    -> {"ids":[...],"count":N}
GET  /stat?path=...          -> {"exists":bool,"bytes":N}
"""
import http.server
import json
import pathlib
import re
import urllib.parse

PORT = 8767
ROOT = pathlib.Path(__file__).resolve().parents[1]
BULK = ROOT / "temp" / "hltv_bulk"
BULK.mkdir(parents=True, exist_ok=True)
CF_SCRIPT = re.compile(rb'<script[^>]*?/cdn-cgi/challenge-platform/[^>]*?>.*?</script>', re.S)
CF_TAG = re.compile(rb'<script[^>]+src\s*=\s*["\'][^"\']*challenge-platform', re.I)
SAVED: list[int] = []


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[bridge] {fmt % args}", flush=True)

    def _out(self, code, payload):
        body = json.dumps(payload).encode() if code != 204 else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_OPTIONS(self):
        self._out(204, {})

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/ping":
            return self._out(200, {"ok": True, "saved": len(SAVED)})
        if u.path == "/ids":
            ids = sorted(int(p.stem.split("_", 1)[1]) for p in BULK.glob("mapstats_*.html")
                         if p.stem.split("_", 1)[1].isdigit())
            return self._out(200, {"ids": ids, "count": len(ids)})
        if u.path == "/queue":
            f = BULK / "queue" / "all.txt"
            ids = [int(x) for x in f.read_text(encoding="utf-8").split()] if f.exists() else []
            return self._out(200, {"ids": ids, "count": len(ids)})
        return self._out(404, {"error": "not found"})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/save":
            return self._out(404, {"error": "not found"})
        q = urllib.parse.parse_qs(u.query)
        ident = (q.get("id") or [""])[0]
        force = (q.get("force") or ["1"])[0] != "0"
        if not re.fullmatch(r"[1-9]\d*", ident):
            return self._out(400, {"error": "bad id"})
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if len(body) < 20000:
            return self._out(422, {"error": "suspiciously small page", "bytes": len(body)})
        # Cloudflare injects an inline 'precursor' loader into every response; only a real
        # <script src=...challenge-platform...> tag marks an unresolved challenge page.
        if CF_TAG.search(body):
            return self._out(422, {"error": "challenge tag", "bytes": len(body)})
        if b"stats-table" not in body or b"st-kills" not in body:
            return self._out(422, {"error": "no scoreboard", "bytes": len(body)})
        out = BULK / f"mapstats_{int(ident)}.html"
        if out.exists() and not force:
            return self._out(200, {"ok": True, "skipped": True, "id": int(ident)})
        out.write_bytes(body)
        SAVED.append(int(ident))
        print(f"[bridge] saved mapstats_{int(ident)}.html ({len(body)} bytes) total={len(SAVED)}", flush=True)
        return self._out(200, {"ok": True, "id": int(ident), "bytes": len(body)})


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", p.parse_args().port), Handler)
    print(f"[bridge2] listening on 127.0.0.1:{s.server_address[1]} -> {BULK}", flush=True)
    s.serve_forever()
