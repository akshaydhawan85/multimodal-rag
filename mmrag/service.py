"""The application layer: collections of ingested folders, questions, citations and media access."""
import hashlib
import os

from .index import Index
from .ingest import ingest_folder
from .safety import Rejected, inside, resolve_allowed_path

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
        ".webp": "image/webp", ".svg": "image/svg+xml"}
MAX_QUESTION = 2000
VALID_MODALITIES = {"text", "table", "image"}


class NotFound(LookupError):
    pass


class Collection:
    def __init__(self, root, result):
        self.root, self.docs, self.chunks = root, {d.id: d for d in result.docs}, result.chunks
        self.index = Index()
        for c in result.chunks:
            self.index.add(c)
        self.stats = {"files": len(result.docs), "chunks": len(result.chunks), "redactions": result.redactions,
                      "secret_files_skipped": result.skipped_secret, "too_large_skipped": result.skipped_large,
                      "truncated": result.truncated}
        by = {"text": 0, "table": 0, "image": 0}
        for d in result.docs:
            by[d.modality] += 1
        self.stats["by_modality"] = by
        self.stats["images_without_caption"] = sum(1 for d in result.docs if d.modality == "image" and d.meta.get("caption") == "none"
                                                   and not d.meta.get("referenced_by_alt"))


class Library:
    def __init__(self, allowed_roots, llm=None, captioner=None, k=5):
        self.allowed_roots, self.llm, self.captioner, self.k = list(allowed_roots), llm, captioner, k
        self.collections: dict[str, Collection] = {}

    def ingest(self, path: str) -> dict:
        root = resolve_allowed_path(path, self.allowed_roots)
        cid = hashlib.sha1(root.encode()).hexdigest()[:10]
        self.collections[cid] = Collection(root, ingest_folder(root, self.captioner))
        return {"collection_id": cid, "root": os.path.basename(root), **self.collections[cid].stats}

    def _get(self, cid):
        if cid not in self.collections:
            raise NotFound("unknown collection; ingest a folder first")
        return self.collections[cid]

    def overview(self, cid):
        c = self._get(cid)
        return {"collection_id": cid, "root": os.path.basename(c.root), **c.stats}

    def ask(self, cid: str, question: str, modalities=None) -> dict:
        c = self._get(cid)
        question = (question or "").strip()
        if not question or len(question) > MAX_QUESTION:
            raise Rejected(f"ask a question of 1-{MAX_QUESTION} characters")
        mods = [m for m in (modalities or []) if m in VALID_MODALITIES] or None
        if modalities and not mods:
            raise Rejected("modalities must be a list drawn from text, table, image")
        hits = c.index.search(question, k=self.k, modalities=mods)
        if not hits:
            return {"answer": "I couldn't find anything relevant in these files.", "mode": "none", "citations": []}
        cites = []
        for n, (score, ch, why) in enumerate(hits, 1):
            doc = c.docs[ch.doc_id]
            cites.append({"n": n, "doc_id": doc.id, "path": ch.path, "modality": ch.modality, "loc": ch.loc,
                          "title": ch.title, "snippet": ch.text[:400], "score": round(score, 4), "signals": why,
                          "media": doc.modality == "image"})
        offline = "Most relevant sources:\n" + "\n".join(
            f"[{x['n']}] {x['modality']} · {x['path']} · {x['loc']}\n    {x['snippet'][:240].replace(chr(10), ' / ')}" for x in cites)
        if not self.llm:
            return {"answer": offline, "mode": "offline", "citations": cites}
        context = "\n\n".join(f"[{x['n']}] ({x['modality']}, {x['path']}, {x['loc']})\n{x['snippet']}" for x in cites)
        try:
            from .llm import SYSTEM_PROMPT
            answer = self.llm(SYSTEM_PROMPT, f"Excerpts:\n\n{context}\n\nQuestion: {question}")
            return {"answer": answer, "mode": "model", "citations": cites}
        except Exception as exc:                   # the provider failing must not break search
            return {"answer": f"Model unavailable ({type(exc).__name__}); showing sources instead.\n\n{offline}",
                    "mode": "offline", "citations": cites}

    def media(self, cid: str, doc_id: int):
        """Return (bytes, mime) for an ingested image, re-checking that it still lives inside the collection."""
        c = self._get(cid)
        doc = c.docs.get(doc_id)
        if not doc or doc.modality != "image":
            raise NotFound("no such image")
        full = os.path.realpath(os.path.join(c.root, doc.path))
        mime = MIME.get(os.path.splitext(full)[1].lower())
        if not mime or not inside(full, c.root) or not os.path.isfile(full):
            raise NotFound("no such image")
        with open(full, "rb") as f:
            return f.read(), mime
