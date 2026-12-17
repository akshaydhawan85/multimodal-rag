"""Turn a folder of mixed files into searchable chunks.

Modalities
  text   .md .markdown .txt .rst .html .htm   split on headings / paragraph groups, line ranges kept
  table  .csv .tsv                            a schema+statistics chunk, then small groups of rows ("col: value")
  image  .png .jpg .jpeg .gif .webp .svg     searchable through text ABOUT the image: a <name>.caption.txt sidecar,
                                              alt text from Markdown/HTML that references it, SVG title/desc/text,
                                              the file name, and (optionally) a caption from a vision model you supply

Nothing here executes or renders untrusted content. All text is secret-redacted before it is stored.
"""
import csv
import os
import re
import struct
from dataclasses import dataclass, field
from html.parser import HTMLParser

from .redact import is_secret_file, redact

TEXT_EXT = {".md", ".markdown", ".txt", ".rst", ".html", ".htm"}
TABLE_EXT = {".csv", ".tsv"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".idea", ".vscode"}
MAX_TEXT_BYTES = 1_000_000
MAX_IMAGE_BYTES = 5_000_000
MAX_FILES = 2_000
MAX_ROWS = 20_000
MAX_COLS = 50
MAX_CELL = 200
ROWS_PER_CHUNK = 5
CHUNK_CHARS = 900


@dataclass
class Doc:
    id: int
    path: str            # relative to the ingested root, forward slashes
    modality: str
    title: str
    size: int
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk:
    doc_id: int
    path: str
    modality: str
    loc: str             # "lines 3-9", "rows 6-10", "image"
    title: str
    text: str


@dataclass
class Result:
    docs: list = field(default_factory=list)
    chunks: list = field(default_factory=list)
    redactions: int = 0
    skipped_secret: int = 0
    skipped_large: int = 0
    skipped_other: int = 0
    truncated: bool = False


# ---------------------------------------------------------------- text
def chunk_text(text: str, max_chars: int = CHUNK_CHARS):
    """Return [(start_line, end_line, heading, body)]. Headings start a new chunk; long runs split at blank lines."""
    entries = []                                   # (line number, text); very long lines are cut but keep their number
    for no, line in enumerate(text.splitlines(), 1):
        if len(line) > max_chars * 2:
            entries.extend((no, line[i:i + max_chars]) for i in range(0, len(line), max_chars))
        else:
            entries.append((no, line))
    out, buf, start, heading = [], [], 1, ""

    def flush():
        body = "\n".join(t for _, t in buf).strip()
        if body:
            out.append((buf[0][0] if buf else start, buf[-1][0], heading, body))

    for no, line in entries:
        is_heading = bool(re.match(r"#{1,6}\s+\S", line.strip()))
        size = sum(len(t) + 1 for _, t in buf)
        if buf and (is_heading or (not line.strip() and size >= max_chars) or size + len(line) > max_chars * 1.5):
            flush()
            buf = []
        if is_heading:
            heading = line.strip().lstrip("#").strip()
        buf.append((no, line))
    flush()
    return out


class _HTMLText(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table", "ul", "ol"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.images, self.title, self._skip, self._in_title = [], [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "img":
            a = dict(attrs)
            if a.get("src"):
                self.images.append((a["src"], a.get("alt") or ""))
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag in ("h1", "h2", "h3"):
            self.parts.append("\n# ")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str):
    p = _HTMLText()
    p.feed(html)
    p.close()
    text = re.sub(r"\n{3,}", "\n\n", "".join(p.parts))
    return text.strip(), p.title.strip(), p.images


_MD_IMG = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)")


# ---------------------------------------------------------------- tables
def _num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _fmt(x: float) -> str:
    return str(int(x)) if x == int(x) else f"{x:.4g}"


def table_chunks(path: str, text: str, delimiter: str):
    """Return (title, [(loc, body)], info). First chunk describes the schema; the rest carry the rows."""
    rows = []
    reader = csv.reader(text.splitlines(), delimiter=delimiter)
    truncated = False
    for r in reader:
        if not any(c.strip() for c in r):
            continue
        if len(rows) > MAX_ROWS:
            truncated = True
            break
        rows.append([c.strip()[:MAX_CELL] for c in r[:MAX_COLS]])
    if not rows:
        return os.path.basename(path), [], {"rows": 0}
    header, data = rows[0], rows[1:]
    header = [h or f"column{i + 1}" for i, h in enumerate(header)]
    describe = []
    for i, h in enumerate(header):
        col = [r[i] for r in data if i < len(r) and r[i] != ""]
        nums = [n for n in (_num(c) for c in col) if n is not None]
        if col and len(nums) >= 0.8 * len(col):
            describe.append(f"{h} (numeric, min {_fmt(min(nums))}, max {_fmt(max(nums))}, mean {_fmt(sum(nums) / len(nums))})")
        else:
            describe.append(f"{h} (text, {len({c for c in col})} distinct)")
    schema = f"Table {os.path.basename(path)} with {len(data)} rows. Columns: " + "; ".join(describe) + "."
    out = [("schema", schema)]
    for s in range(0, len(data), ROWS_PER_CHUNK):
        group = data[s:s + ROWS_PER_CHUNK]
        lines = ["; ".join(f"{header[i]}: {v}" for i, v in enumerate(r) if i < len(header) and v != "") for r in group]
        out.append((f"rows {s + 1}-{s + len(group)}", "\n".join(lines)))
    return os.path.basename(path), out, {"rows": len(data), "columns": header, "truncated": truncated}


# ---------------------------------------------------------------- images
def image_info(name: str, head: bytes, whole_text: str = ""):
    """Best-effort (format, width, height, svg_text) from header bytes; never raises."""
    ext = os.path.splitext(name)[1].lower().lstrip(".")
    fmt, w, h, svg = ext.replace("jpeg", "jpg"), None, None, ""
    try:
        if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
        elif head[:6] in (b"GIF87a", b"GIF89a") and len(head) >= 10:
            w, h = struct.unpack("<HH", head[6:10])
        elif head[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(head):
                if head[i] != 0xFF:
                    i += 1
                    continue
                marker = head[i + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                seglen = struct.unpack(">H", head[i + 2:i + 4])[0]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    h, w = struct.unpack(">HH", head[i + 5:i + 9])
                    break
                i += 2 + seglen
        elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            kind = head[12:16]
            if kind == b"VP8X" and len(head) >= 30:
                w = 1 + int.from_bytes(head[24:27], "little")
                h = 1 + int.from_bytes(head[27:30], "little")
            elif kind == b"VP8 " and len(head) >= 30:
                w, h = struct.unpack("<HH", head[26:30])
                w, h = w & 0x3FFF, h & 0x3FFF
            elif kind == b"VP8L" and len(head) >= 25:
                bits = int.from_bytes(head[21:25], "little")
                w, h = (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        elif ext == "svg":
            root = re.search(r"<svg\b[^>]*>", whole_text, re.I | re.S)
            if root:
                tag = root.group(0)
                wm, hm = (re.search(rf'\b{k}\s*=\s*"([\d.]+)', tag) for k in ("width", "height"))
                vb = re.search(r'viewBox\s*=\s*"[\d.\-]+[ ,]+[\d.\-]+[ ,]+([\d.]+)[ ,]+([\d.]+)', tag)
                if wm and hm:
                    w, h = int(float(wm.group(1))), int(float(hm.group(1)))
                elif vb:
                    w, h = int(float(vb.group(1))), int(float(vb.group(2)))
            bits = []
            for tagname in ("title", "desc", "text"):
                bits += [re.sub(r"<[^>]+>", " ", m).strip() for m in re.findall(rf"<{tagname}\b[^>]*>(.*?)</{tagname}>", whole_text, re.I | re.S)]
            svg = " ".join(b for b in bits if b)[:2000]
    except (struct.error, ValueError, IndexError):
        pass
    return fmt, w, h, svg


def _words_from_name(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[_\-.]+|(?<=[a-z])(?=[A-Z])", " ", stem).strip()


# ---------------------------------------------------------------- folder walk
def ingest_folder(root: str, captioner=None) -> Result:
    """`captioner(data: bytes, mime: str) -> str` is optional: plug in a vision model to caption uncaptioned images."""
    res = Result()
    root = os.path.realpath(root)
    files = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not os.path.islink(os.path.join(dirpath, d)))
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            ext = os.path.splitext(fn)[1].lower()
            if is_secret_file(fn):
                res.skipped_secret += 1
            elif ext not in TEXT_EXT | TABLE_EXT | IMAGE_EXT or os.path.islink(full):
                res.skipped_other += 1
            else:
                files.append((full, ext))
    if len(files) > MAX_FILES:
        files, res.truncated = files[:MAX_FILES], True

    alts: dict[str, list[str]] = {}             # absolute image path -> alt texts that reference it
    captions: dict[str, str] = {}               # absolute image path -> sidecar caption
    image_names = {full for full, ext in files if ext in IMAGE_EXT}
    pending_text = []

    def read(full, limit):
        if os.path.getsize(full) > limit:
            res.skipped_large += 1
            return None
        with open(full, "rb") as f:
            return f.read().decode("utf-8", errors="replace")

    def add_doc(full, modality, title, size, meta=None):
        d = Doc(len(res.docs) + 1, os.path.relpath(full, root).replace(os.sep, "/"), modality, title, size, meta or {})
        res.docs.append(d)
        return d

    def add_chunk(doc, loc, title, text):
        text, n = redact(text)
        res.redactions += n
        res.chunks.append(Chunk(doc.id, doc.path, doc.modality, loc, title, text))

    def resolve_ref(doc_full, src):
        src = src.split("#")[0].split("?")[0]
        if not src or re.match(r"^[a-z][a-z0-9+.-]*:", src, re.I) or src.startswith("/"):
            return None
        ref = os.path.realpath(os.path.join(os.path.dirname(doc_full), src))
        return ref if ref in image_names else None

    for full, ext in files:
        if ext in IMAGE_EXT:
            continue
        stem = full[: -len(ext)]
        if ext == ".txt" and stem.endswith(".caption"):
            base = stem[: -len(".caption")]
            if any(base + e in image_names for e in IMAGE_EXT):
                text = read(full, 20_000)
                if text:
                    for e in IMAGE_EXT:
                        if base + e in image_names:
                            captions[base + e] = text.strip()
                continue
        text = read(full, MAX_TEXT_BYTES)
        if text is None:
            continue
        if ext in TABLE_EXT:
            title, parts, info = table_chunks(full, text, "\t" if ext == ".tsv" else ",")
            if not parts:
                continue
            doc = add_doc(full, "table", title, len(text), info)
            for loc, body in parts:
                add_chunk(doc, loc, "", body)
            continue
        title = ""
        if ext in (".html", ".htm"):
            text, title, imgs = html_to_text(text)
            for src, alt in imgs:
                ref = resolve_ref(full, src)
                if ref and alt:
                    alts.setdefault(ref, []).append(alt)
            pending_text.append((full, text, title, "part"))
        else:
            for alt, src in _MD_IMG.findall(text):
                ref = resolve_ref(full, src)
                if ref and alt:
                    alts.setdefault(ref, []).append(alt)
            pending_text.append((full, text, title, "lines"))

    for full, text, title, kind in pending_text:
        parts = chunk_text(text)
        if not parts:
            continue
        doc = add_doc(full, "text", title or next((h for _, _, h, _ in parts if h), os.path.basename(full)), len(text))
        for n, (a, b, heading, body) in enumerate(parts, 1):
            add_chunk(doc, f"lines {a}-{b}" if kind == "lines" else f"part {n}", heading, body)

    for full in sorted(image_names):
        size = os.path.getsize(full)
        if size > MAX_IMAGE_BYTES:
            res.skipped_large += 1
            continue
        with open(full, "rb") as f:
            data = f.read()
        whole = data.decode("utf-8", errors="replace") if full.lower().endswith(".svg") else ""
        fmt, w, h, svg_text = image_info(full, data[:65536], whole)
        parts, caption_src = [], "none"
        if full in captions:
            parts.append(captions[full])
            caption_src = "sidecar"
        elif captioner:
            try:
                mime = {"jpg": "image/jpeg", "svg": "image/svg+xml"}.get(fmt, f"image/{fmt}")
                auto = (captioner(data, mime) or "").strip()
            except Exception:                    # a failing captioner must never break ingestion
                auto = ""
            if auto:
                parts.append(auto)
                caption_src = "model"
        parts += alts.get(full, [])
        if svg_text:
            parts.append(svg_text)
        label = _words_from_name(full)
        dims = f"{w}x{h} " if w and h else ""
        parts.append(f"Image file {label} ({dims}{fmt}).")
        doc = add_doc(full, "image", label, size, {"format": fmt, "width": w, "height": h, "caption": caption_src,
                                                    "referenced_by_alt": len(alts.get(full, []))})
        add_chunk(doc, "image", label, "\n".join(parts))
    return res
