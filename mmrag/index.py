"""Hybrid retrieval: BM25 (exact words) + hashed vectors (word and character-trigram features), fused with
reciprocal-rank fusion.

The vectors are NOT learned embeddings. They are feature-hashed bags of stems and character trigrams, which makes
retrieval tolerant of typos and word forms ("invoise", "invoices") but not of true synonyms. Swap in a real
embedding model by replacing `vectorize` if you need that.
"""
import math
import re
import zlib
from collections import Counter, defaultdict

STOPWORDS = frozenset("""a an the is are was were be been do does did how what where when which who why whom this that these
those of in on at to for from by with about into and or not it its as if then than can could should would will i me my we
you your show tell explain describe find give list please there here image images picture photo table file""".split())
_WORD = re.compile(r"[A-Za-z0-9]+")
_SUFFIXES = ("ations", "ation", "ings", "ing", "ers", "er", "ed", "es", "s")
K_RRF = 60
VEC_MIN = 0.08          # weakest cosine similarity that counts on its own; unrelated queries stay below ~0.07


def stem(t: str) -> str:
    for suf in _SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            t = t[: -len(suf)]
            break
    return t[:-1] if t.endswith("e") and len(t) > 4 else t


def words(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text):
        # split camelCase / letter-digit joins, keep the original too
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", w)
        out += [p.lower() for p in parts] if len(parts) > 1 else [w.lower()]
    return out


def analyze(text: str, drop_stop: bool = True) -> list[str]:
    return [stem(w) for w in words(text) if not (drop_stop and w in STOPWORDS) and len(w) > 1]


def _h(feature: str) -> int:
    return zlib.crc32(feature.encode()) & 0x3FFFF


def vectorize(text: str) -> dict[int, float]:
    tf = Counter()
    for w in words(text):
        if w in STOPWORDS or len(w) < 2:
            continue
        tf["w:" + stem(w)] += 1
        if len(w) >= 4:
            padded = f"^{w}$"
            for i in range(len(padded) - 2):
                tf["t:" + padded[i:i + 3]] += 0.35
    vec = {_h(f): (1 + math.log(c)) if f.startswith("w:") else c for f, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {k: v / norm for k, v in vec.items()}


def cosine(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


class Index:
    def __init__(self, k1: float = 1.4, b: float = 0.75):
        self.chunks, self.k1, self.b = [], k1, b
        self.post = defaultdict(list)        # term -> [(chunk idx, tf)]
        self.lengths, self.vecs = [], []

    def add(self, chunk):
        i = len(self.chunks)
        # the title, path words and body all count; the title and file name get a second weight
        text = f"{chunk.title} {chunk.title} {chunk.path.replace('/', ' ')} {chunk.text}"
        terms = analyze(text)
        for t, c in Counter(terms).items():
            self.post[t].append((i, c))
        self.chunks.append(chunk)
        self.lengths.append(len(terms) or 1)
        self.vecs.append(vectorize(text))

    def _bm25(self, query: str, allowed):
        n, avg = len(self.chunks), (sum(self.lengths) / len(self.lengths) if self.lengths else 1)
        scores = defaultdict(float)
        for t in set(analyze(query)):
            plist = self.post.get(t, [])
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, tf in plist:
                if allowed(i):
                    scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / avg))
        return scores

    def search(self, query: str, k: int = 5, modalities=None, per_doc: int = 2):
        if not self.chunks or not analyze(query):
            return []
        mods = set(modalities) if modalities else None
        allowed = (lambda i: self.chunks[i].modality in mods) if mods else (lambda i: True)
        lexical = self._bm25(query, allowed)
        qv = vectorize(query)
        sims = {i: s for i, v in enumerate(self.vecs) if allowed(i) and (s := cosine(qv, v)) > 0}
        lex_rank = sorted(lexical, key=lexical.get, reverse=True)
        vec_rank = [i for i in sorted(sims, key=sims.get, reverse=True) if sims[i] >= VEC_MIN]
        fused = defaultdict(float)
        for ranks in (lex_rank, vec_rank):
            for r, i in enumerate(ranks):
                fused[i] += 1.0 / (K_RRF + r + 1)
        out, seen = [], Counter()
        for i in sorted(fused, key=lambda x: (-fused[x], x)):
            c = self.chunks[i]
            if seen[c.doc_id] >= per_doc:
                continue
            seen[c.doc_id] += 1
            out.append((fused[i], c, {"bm25": round(lexical.get(i, 0.0), 3), "vector": round(sims.get(i, 0.0), 3)}))
            if len(out) >= k:
                break
        return out
