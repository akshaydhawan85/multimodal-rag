"""HTTP server: JSON API, media endpoint and static UI. Standard library only.

Safe by default: loopback bind, Host-header check (DNS rebinding), JSON-only POST, 64 KB body cap, strict CSP,
optional bearer token (MMRAG_TOKEN). Images are served only from ingested, re-verified paths, with a sandboxing CSP.
"""
import hmac
import json
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .safety import Rejected
from .service import Library, NotFound

WEB = pathlib.Path(__file__).resolve().parent.parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
MAX_BODY = 64 * 1024
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; base-uri 'none'; "
       "form-action 'none'; frame-ancestors 'none'")
MEDIA_CSP = "default-src 'none'; sandbox"


def make_server(library: Library, host="127.0.0.1", port=8000, token=None, allowed_hosts=None):
    loopback = host in ("127.0.0.1", "localhost", "::1")
    hosts = set(allowed_hosts or ([] if not loopback else ["localhost", "127.0.0.1", "[::1]"]))

    class Handler(BaseHTTPRequestHandler):
        server_version = "MultimodalRAG"

        def _send(self, code, body, ctype="application/json", csp=CSP):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", csp)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _err(self, code, msg):
            self._send(code, {"error": msg})

        def _host_ok(self):
            if not hosts:
                return True
            h = self.headers.get("Host", "").lower()
            name = h.split("]")[0] + "]" if h.startswith("[") else (h.rsplit(":", 1)[0] if ":" in h else h)
            return name in hosts

        def _authorized(self):
            if not token:
                return True
            given = self.headers.get("Authorization", "")
            return given.startswith("Bearer ") and hmac.compare_digest(given[7:].encode(), token.encode())

        def _json_body(self):
            if "application/json" not in self.headers.get("Content-Type", ""):
                raise Rejected("Content-Type must be application/json")
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise OverflowError
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                raise Rejected("invalid JSON") from None
            if not isinstance(body, dict):
                raise Rejected("JSON object expected")
            return body

        def do_GET(self):
            if not self._host_ok():
                return self._err(403, "host not allowed")
            u = urlparse(self.path)
            if u.path in STATIC:
                name, ctype = STATIC[u.path]
                return self._send(200, (WEB / name).read_bytes(), ctype)
            if u.path == "/health":
                return self._send(200, {"status": "ok", "collections": len(library.collections),
                                        "mode": "model" if library.llm else "offline"})
            if not u.path.startswith("/api/"):
                return self._err(404, "not found")
            if not self._authorized():
                return self._err(401, "token required")
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/api/overview":
                    return self._send(200, library.overview(q.get("collection_id", "")))
                if u.path == "/api/collections":
                    return self._send(200, {"collections": [library.overview(k) for k in library.collections]})
                if u.path == "/api/media":
                    data, mime = library.media(q.get("collection_id", ""), int(q.get("doc_id", "0")))
                    return self._send(200, data, mime, MEDIA_CSP)
            except NotFound as e:
                return self._err(404, str(e))
            except (Rejected, ValueError) as e:
                return self._err(400, str(e))
            self._err(404, "not found")

        def do_POST(self):
            if not self._host_ok():
                return self._err(403, "host not allowed")
            if not self.path.startswith("/api/"):
                return self._err(404, "not found")
            if not self._authorized():
                return self._err(401, "token required")
            try:
                body = self._json_body()
                if self.path == "/api/ingest":
                    return self._send(200, library.ingest(str(body.get("path", ""))))
                if self.path == "/api/ask":
                    mods = body.get("modalities")
                    if mods is not None and not isinstance(mods, list):
                        raise Rejected("modalities must be a list")
                    return self._send(200, library.ask(str(body.get("collection_id", "")), str(body.get("question", "")), mods))
                self._err(404, "not found")
            except OverflowError:
                self._err(413, "request too large")
            except NotFound as e:
                self._err(404, str(e))
            except Rejected as e:
                self._err(400, str(e))
            except Exception:
                self._err(500, "internal error")

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer((host, port), Handler)
