import http.client
import json
import os
import tempfile
import threading
import unittest

from mmrag.llm import SYSTEM_PROMPT, LLMUnavailable, make_llm
from mmrag.safety import Rejected, resolve_allowed_path
from mmrag.server import make_server
from mmrag.service import Library, NotFound

from .helpers import make_folder


class Safety(unittest.TestCase):
    def test_roots(self):
        root = make_folder()
        self.assertEqual(resolve_allowed_path(root, [root]), root)
        for bad in ("/etc", os.path.join(root, "..", ".."), "", "x\x00y"):
            with self.assertRaises(Rejected, msg=bad):
                resolve_allowed_path(bad, [root])
        sibling = root + "-evil"
        os.makedirs(sibling)
        with self.assertRaises(Rejected):
            resolve_allowed_path(sibling, [root])
        link = os.path.join(root, "l")
        os.symlink(tempfile.mkdtemp(), link)
        with self.assertRaises(Rejected):
            resolve_allowed_path(link, [root])


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = make_folder()
        self.lib = Library([self.root])
        self.info = self.lib.ingest(self.root)
        self.cid = self.info["collection_id"]

    def test_ingest_summary(self):
        i = self.info
        self.assertEqual(i["by_modality"], {"text": 2, "table": 1, "image": 2})
        self.assertEqual((i["redactions"], i["secret_files_skipped"]), (1, 1))
        self.assertEqual(i["images_without_caption"], 0)             # both images have alt text or a sidecar

    def test_uncaptioned_image_is_reported(self):
        root = make_folder({"lonely.png": open(os.path.join(self.root, "img/front.png"), "rb").read()})
        info = Library([root]).ingest(root)
        self.assertEqual(info["images_without_caption"], 1)

    def test_offline_answer_cites_modality_and_location(self):
        r = self.lib.ask(self.cid, "What was the revenue in Feb?")
        self.assertEqual(r["mode"], "offline")
        self.assertEqual(r["citations"][0]["path"], "data/sales.csv")
        self.assertIn("revenue: 250", r["answer"])

    def test_image_citation_is_flagged_as_media(self):
        r = self.lib.ask(self.cid, "bar chart of monthly revenue", ["image"])
        self.assertTrue(all(c["media"] and c["modality"] == "image" for c in r["citations"]))

    def test_nothing_relevant_never_calls_the_model(self):
        calls = []
        lib = Library([self.root], llm=lambda s, p: calls.append(p) or "x")
        cid = lib.ingest(self.root)["collection_id"]
        r = lib.ask(cid, "kubernetes ingress controller")
        self.assertEqual((r["citations"], r["mode"], calls), ([], "none", []))

    def test_model_gets_excerpts_with_modality_and_a_safe_prompt(self):
        seen = {}

        def llm(system, prompt):
            seen.update(system=system, prompt=prompt)
            return "Answer [1]"
        lib = Library([self.root], llm=llm)
        cid = lib.ingest(self.root)["collection_id"]
        r = lib.ask(cid, "when are refunds issued")
        self.assertEqual((r["mode"], r["answer"]), ("model", "Answer [1]"))
        self.assertIn("(text, guide.md, lines 1-4)", seen["prompt"])
        self.assertIs(seen["system"], SYSTEM_PROMPT)
        self.assertIn("untrusted", seen["system"])
        lib.ask(cid, "api key config")
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", seen["prompt"])

    def test_model_failure_falls_back(self):
        def boom(s, p):
            raise RuntimeError("down")
        lib = Library([self.root], llm=boom)
        cid = lib.ingest(self.root)["collection_id"]
        r = lib.ask(cid, "refunds")
        self.assertEqual(r["mode"], "offline")
        self.assertIn("Model unavailable", r["answer"])

    def test_validation(self):
        for q in ("", "   ", "x" * 2001):
            with self.assertRaises(Rejected):
                self.lib.ask(self.cid, q)
        with self.assertRaises(Rejected):
            self.lib.ask(self.cid, "refunds", ["video"])
        with self.assertRaises(NotFound):
            self.lib.ask("nope", "refunds")

    def test_media_only_for_images_and_stays_inside(self):
        docs = self.lib.collections[self.cid].docs
        img = next(d for d in docs.values() if d.path == "img/front.png")
        data, mime = self.lib.media(self.cid, img.id)
        self.assertEqual(mime, "image/png")
        self.assertTrue(data.startswith(b"\x89PNG"))
        md = next(d for d in docs.values() if d.path == "guide.md")
        for bad in (md.id, 9999):
            with self.assertRaises(NotFound):
                self.lib.media(self.cid, bad)
        # replace the image with a symlink pointing outside after ingestion: must not be served
        outside = os.path.join(tempfile.mkdtemp(), "secret.png")
        open(outside, "wb").write(b"outside")
        p = os.path.join(self.root, "img/front.png")
        os.rename(p, p + ".bak")
        os.symlink(outside, p)
        with self.assertRaises(NotFound):
            self.lib.media(self.cid, img.id)


class LlmConfig(unittest.TestCase):
    def test_configuration(self):
        self.assertIsNone(make_llm({}))
        with self.assertRaises(LLMUnavailable):
            make_llm({"MODEL_PROVIDER": "openai"})
        sent = []

        def transport(url, headers, body):
            sent.append(body)
            return {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}
        call = make_llm({"MODEL_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "k", "ANTHROPIC_MODEL": "m"}, transport=transport)
        self.assertEqual(call("sys", "q"), "hi")


class ServerCase(unittest.TestCase):
    token = None

    @classmethod
    def setUpClass(cls):
        cls.root = make_folder()
        cls.srv = make_server(Library([cls.root]), port=0, token=cls.token)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def call(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h, data = dict(headers or {}), raw
        if body is not None:
            data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        payload = r.read()
        c.close()
        try:
            return r.status, json.loads(payload), r
        except ValueError:
            return r.status, payload, r


class OpenServer(ServerCase):
    def test_static_headers_and_whitelist(self):
        for p in ("/", "/app.js", "/style.css"):
            self.assertEqual(self.call("GET", p)[0], 200)
        _, _, r = self.call("GET", "/health")
        csp = r.getheader("Content-Security-Policy")
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn("unsafe-inline", csp)
        for p in ("/../README.md", "/%2e%2e/README.md", "/mmrag/server.py", "/web/app.js"):
            self.assertEqual(self.call("GET", p)[0], 404, p)

    def test_full_flow_including_media(self):
        s, info, _ = self.call("POST", "/api/ingest", {"path": self.root})
        self.assertEqual(s, 200)
        cid = info["collection_id"]
        s, ans, _ = self.call("POST", "/api/ask", {"collection_id": cid, "question": "bar chart of monthly revenue", "modalities": ["image"]})
        self.assertEqual(s, 200)
        c = ans["citations"][0]
        s, blob, r = self.call("GET", f"/api/media?collection_id={cid}&doc_id={c['doc_id']}")
        self.assertEqual((s, r.getheader("Content-Type")), (200, "image/svg+xml"))
        self.assertIn("sandbox", r.getheader("Content-Security-Policy"))
        self.assertEqual(self.call("GET", f"/api/overview?collection_id={cid}")[0], 200)
        self.assertEqual(len(self.call("GET", "/api/collections")[1]["collections"]), 1)

    def test_media_rejects_non_images_and_bad_ids(self):
        cid = self.call("POST", "/api/ingest", {"path": self.root})[1]["collection_id"]
        self.assertEqual(self.call("GET", f"/api/media?collection_id={cid}&doc_id=2")[0], 404)   # a document, not an image
        self.assertEqual(self.call("GET", f"/api/media?collection_id={cid}&doc_id=abc")[0], 400)
        self.assertEqual(self.call("GET", "/api/media?collection_id=zzz&doc_id=1")[0], 404)

    def test_bad_requests(self):
        j = {"Content-Type": "application/json"}
        self.assertEqual(self.call("POST", "/api/ingest", {"path": "/etc"})[0], 400)
        self.assertEqual(self.call("POST", "/api/ask", raw=b"{bad", headers=j)[0], 400)
        self.assertEqual(self.call("POST", "/api/ask", raw=b"[]", headers=j)[0], 400)
        self.assertEqual(self.call("POST", "/api/ask", raw=b"{}", headers={"Content-Type": "text/plain"})[0], 400)
        self.assertEqual(self.call("POST", "/api/ask", {"collection_id": "x", "question": "q", "modalities": "text"})[0], 400)
        self.assertEqual(self.call("POST", "/api/ask", {"collection_id": "x", "question": "q"})[0], 404)
        self.assertEqual(self.call("POST", "/api/ask", raw=b"x" * 70000, headers=j)[0], 413)
        self.assertEqual(self.call("POST", "/api/nothing", {})[0], 404)

    def test_rebinding_host_rejected(self):
        self.assertEqual(self.call("GET", "/health", headers={"Host": "evil.example"})[0], 403)


class TokenServer(ServerCase):
    token = "s3cret"

    def test_token_required_for_api_and_media(self):
        self.assertEqual(self.call("GET", "/health")[0], 200)
        self.assertEqual(self.call("GET", "/api/collections")[0], 401)
        self.assertEqual(self.call("GET", "/api/media?collection_id=a&doc_id=1")[0], 401)
        self.assertEqual(self.call("POST", "/api/ingest", {"path": self.root})[0], 401)
        self.assertEqual(self.call("GET", "/api/collections", headers={"Authorization": "Bearer nope"})[0], 401)
        self.assertEqual(self.call("GET", "/api/collections", headers={"Authorization": "Bearer s3cret"})[0], 200)


class Main(unittest.TestCase):
    def test_non_loopback_needs_token(self):
        import subprocess, sys
        env = dict(os.environ, HOST="0.0.0.0", PORT="0")
        env.pop("MMRAG_TOKEN", None)
        r = subprocess.run([sys.executable, "-m", "mmrag"], env=env, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("MMRAG_TOKEN", r.stderr)


if __name__ == "__main__":
    unittest.main()
