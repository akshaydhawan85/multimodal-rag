# Multimodal RAG

[![ci](https://github.com/akshaydhawan85/multimodal-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/akshaydhawan85/multimodal-rag/actions/workflows/ci.yml)

**Search and question a folder that mixes documents, tables and images, and get answers that cite where each fact came from.**

```text
handbook.md                · lines 5-8     "We open at 7am on weekdays ..."
sales.csv                  · rows 1-5      "month: January; drink: espresso; units: 1200 ..."
images/revenue-chart.svg   · image         "Bar chart of revenue by month ..."
```

- Pure Python **standard library**. No vector database, no build step, nothing to install.
- **Hybrid retrieval**: BM25 for exact words plus hashed character-trigram vectors for typo tolerance, fused with reciprocal-rank fusion.
- Works **offline**; an LLM (Anthropic, OpenAI or Bedrock) is optional and only writes the final wording.
- An original implementation of the multimodal retrieval-augmented-generation (RAG) pattern. 39 tests.

```bash
python3 -m mmrag examples/sample             # then open http://127.0.0.1:8000
python3 -m unittest discover -s tests -t .   # run the tests
```

Try: *"When do you open on weekends?"*, *"What was revenue in March?"*, *"Show the bar chart of revenue"*.

---

## Table of contents

1. [Why this exists](#why-this-exists)
2. [How it works](#how-it-works)
3. [How each modality becomes searchable](#how-each-modality-becomes-searchable)
4. [Quick start](#quick-start)
5. [Using it from Python](#using-it-from-python)
6. [HTTP API reference](#http-api-reference)
7. [Configuration](#configuration)
8. [Security model](#security-model)
9. [Project layout](#project-layout)
10. [Design decisions](#design-decisions)
11. [Testing](#testing)
12. [Limits and honest caveats](#limits-and-honest-caveats)
13. [Extending it](#extending-it)

---

## Why this exists

Company knowledge is rarely just text: policies are in Markdown or HTML, numbers are in spreadsheets, diagrams are images. A useful assistant has to search all three and say **where** each answer came from. This project shows the smallest honest version of that: every kind of file is turned into text chunks that carry a *modality* and a *location*, one index searches them all, and the answer lists its sources.

---

## How it works

### Architecture

```mermaid
flowchart TB
    subgraph Ingest
      FOLDER["Folder of files"] --> WALK["Walk folder<br/>skip symlinks, junk dirs,<br/>secret files, oversized files"]
      WALK --> TXT["Text loader<br/>.md .txt .rst .html"]
      WALK --> TAB["Table loader<br/>.csv .tsv"]
      WALK --> IMG["Image loader<br/>.png .jpg .gif .webp .svg"]
      CAP["Caption sidecar files,<br/>alt text in docs,<br/>optional vision model"] --> IMG
      TXT --> RED["Redact secrets"]
      TAB --> RED
      IMG --> RED
      RED --> CH[("Chunks<br/>modality, path, location, text")]
    end
    subgraph Index
      CH --> BM["BM25 postings<br/>exact words, stemmed"]
      CH --> VEC["Hashed vectors<br/>word stems and character trigrams"]
    end
    subgraph Query
      Q["Question<br/>optional modality filter"] --> BM
      Q --> VEC
      BM --> RRF["Reciprocal-rank fusion<br/>max 2 chunks per file"]
      VEC --> RRF
      RRF --> ANS{"LLM configured?"}
      ANS -->|no| OFF["Offline answer:<br/>cited sources"]
      ANS -->|yes| LLM["LLM answer from numbered excerpts<br/>told excerpts are untrusted<br/>and that it cannot see images"]
      LLM -.->|"provider error"| OFF
    end
```

### One question, step by step

```mermaid
sequenceDiagram
    participant U as Browser UI
    participant S as HTTP server
    participant L as Library
    participant I as Hybrid index
    participant M as LLM, optional
    U->>S: POST /api/ask collection_id, question, modalities
    S->>L: ask
    L->>I: BM25 ranking and vector ranking
    I-->>L: fused top chunks, at most 2 per file
    alt no strong match
        L-->>S: "I couldn't find anything relevant", no model call
    else LLM configured
        L->>M: numbered excerpts with modality and location
        M-->>L: answer citing [1], [2]
    else offline
        L-->>S: sources list
    end
    S-->>U: answer plus citations
    U->>S: GET /api/media for an image citation
    S-->>U: image bytes under a sandboxing CSP
```

### Retrieval in detail

1. **BM25** scores each chunk on the stemmed query terms. The title and file name count double, so a question that names a file finds it.
2. **Hashed vectors** represent each chunk as word-stem features plus character trigrams (weight 0.35). Cosine similarity then tolerates typos and word forms: `refundz` still finds *refunds*. Hashing uses `crc32`, so results are deterministic across runs.
3. **Reciprocal-rank fusion** (`score = sum 1/(60 + rank)`) merges the two rankings without needing comparable scores.
4. **Thresholds**: a vector match counts on its own only above cosine 0.08; unrelated questions score below ~0.07, so the answer is "nothing relevant" instead of a guess.
5. **Modality filter**: restrict a search to `text`, `table` and/or `image`.

> The vectors are **not learned embeddings**. They give typo and word-form tolerance, not synonym understanding. Replace `mmrag.index.vectorize` to use a real embedding model.

---

## How each modality becomes searchable

| Modality | Files | What is indexed |
|---|---|---|
| **text** | `.md .markdown .txt .rst .html .htm` | Chunks split on headings and paragraph groups (about 900 characters) with exact line ranges. HTML is reduced to text; scripts and styles are dropped. |
| **table** | `.csv .tsv` | One **schema chunk**: row count, per-column type, min/max/mean for numeric columns, distinct counts for text columns. Then **row chunks** of 5 rows written as `column: value; column: value`, so a question like "revenue in March" matches the values. |
| **image** | `.png .jpg .jpeg .gif .webp .svg` | Text *about* the image: a `<name>.caption.txt` sidecar, alt text from Markdown or HTML that references the image, SVG `<title>`/`<desc>`/`<text>`, the file name, and the dimensions read from the file header. |

Example of what an image becomes (from `examples/sample`):

```text
modality: image   path: images/espresso-machine.png   loc: image
text: "A photo of the two-group espresso machine behind the counter ...   <- sidecar caption
       Espresso machine photo                                              <- alt text in handbook.md
       Image file espresso machine (64x48 png)."                           <- file name + header
```

**Images are not "understood" unless you give the pipeline something to read.** To caption automatically, pass a vision-model function:

```python
from mmrag.ingest import ingest_folder
res = ingest_folder("docs/", captioner=lambda data, mime: my_vision_model(data, mime))
```

It is called only when no sidecar caption exists, and a failing captioner never breaks ingestion. The UI reports how many images have no caption (they can then only be found by file name).

---

## Quick start

Requirements: Python 3.10+.

```bash
git clone https://github.com/akshaydhawan85/multimodal-rag.git
cd multimodal-rag
python3 -m mmrag examples/sample          # ingest the sample folder and serve the UI on 127.0.0.1:8000
```

Open http://127.0.0.1:8000, type a question, and tick or untick *text / tables / images* to filter. Image results show a thumbnail.

With a model (optional):

```bash
export MODEL_PROVIDER=anthropic ANTHROPIC_API_KEY=... ANTHROPIC_MODEL=<model-id>
python3 -m mmrag /path/to/your/docs
```

Docker:

```bash
docker build -t mmrag .
docker run --rm -p 8000:8000 -e MMRAG_TOKEN=change-me -v "$PWD/examples/sample:/data:ro" mmrag
```

---

## Using it from Python

```python
from mmrag.service import Library

lib = Library(allowed_roots=["/path/to/docs"])
info = lib.ingest("/path/to/docs")            # {'collection_id': '...', 'by_modality': {'text': 2, 'table': 1, 'image': 2}, ...}
r = lib.ask(info["collection_id"], "What was revenue in March?", modalities=["table"])

print(r["mode"])                              # "offline", "model" or "none"
for c in r["citations"]:                      # {'n', 'path', 'modality', 'loc', 'snippet', 'score', 'signals', 'media'}
    print(c["n"], c["modality"], c["path"], c["loc"])

data, mime = lib.media(info["collection_id"], doc_id=3)   # bytes of an ingested image (re-validated on every call)
```

---

## HTTP API reference

All bodies are JSON. `POST` requires `Content-Type: application/json`. If `MMRAG_TOKEN` is set, send `Authorization: Bearer <token>` on every `/api/*` call.

| Method and path | Purpose | Request | Response |
|---|---|---|---|
| `GET /health` | Liveness, no auth | - | `{"status":"ok","collections":1,"mode":"offline"}` |
| `POST /api/ingest` | Ingest a folder under an allowed root | `{"path":"/data"}` | `{"collection_id","root","files","chunks","by_modality","redactions","secret_files_skipped","images_without_caption",...}` |
| `POST /api/ask` | Ask a question | `{"collection_id","question","modalities":["text","table","image"]}` | `{"answer","mode","citations":[...]}` |
| `GET /api/media?collection_id=&doc_id=` | Fetch an ingested image | query string | image bytes, `Content-Security-Policy: default-src 'none'; sandbox` |
| `GET /api/overview?collection_id=` | Stats for a collection | query string | counts per modality, redactions |
| `GET /api/collections` | List collections | - | `{"collections":[...]}` |

Errors: `400` invalid input, `401` token, `403` unexpected `Host`, `404` unknown collection or image, `413` body over 64 KB, `500` generic.

---

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address. Non-loopback requires `MMRAG_TOKEN`. |
| `MMRAG_ALLOWED_ROOTS` | current directory | Colon-separated folders that may be ingested. |
| `MMRAG_TOKEN` | unset | Bearer token for `/api/*`. |
| `MMRAG_ALLOWED_HOSTS` | loopback names | Accepted `Host` header values. |
| `MODEL_PROVIDER` | `offline` | `offline`, `anthropic`, `openai`, `bedrock`. |
| provider variables | - | `ANTHROPIC_API_KEY/MODEL`, `OPENAI_API_KEY/MODEL/BASE_URL`, `BEDROCK_MODEL_ID` |

Ingestion limits: 2,000 files, 1 MB per text file, 20,000 table rows, 50 columns, 200 characters per cell, 5 MB per image.

---

## Security model

| Threat | Defence |
|---|---|
| Ingesting or serving files outside the intended folder | `realpath` + `commonpath` against allowed roots; symlinks inside a folder are never followed; images referenced from outside the folder are ignored. |
| The image endpoint becoming a file server | Serves only ingested **image** documents, re-resolves the path on **every** request (a file swapped for a symlink afterwards is refused), and whitelists MIME types. |
| Hostile SVG running script in the browser | Images are served with `Content-Security-Policy: default-src 'none'; sandbox`; SVG `<script>` content is never treated as text. |
| Secrets in documents | Redacted before storage (keys, tokens, JWTs, `password=` values, private keys); `.env`, `*.pem`, `id_rsa` etc. are skipped. |
| Prompt injection in documents | The model gets numbered excerpts and a system prompt that calls them untrusted data and says it cannot see images; it has no tools. |
| Browser attacks on the local server | Host allow-list (DNS rebinding), JSON-only POST, strict CSP, 64 KB cap, UI uses `textContent` only. |

---

## Project layout

```text
mmrag/
  __main__.py      entry point
  ingest.py        loaders for text, tables, images; folder walk; caption sidecars; image header parsing
  index.py         tokenising, stemming, BM25, hashed vectors, reciprocal-rank fusion
  service.py       Library: ingest, ask, media, collections
  server.py        HTTP server and security headers
  safety.py        allowed-root checks
  redact.py        secret patterns
  llm.py           provider selection and the system prompt
  model_gateway.py one interface over Anthropic, OpenAI and Bedrock
web/               index.html, app.js, style.css
examples/sample/   handbook.md, sales.csv, an SVG chart and a PNG with a caption
tests/             ingestion, retrieval, service and live-HTTP tests
```

---

## Design decisions

- **One chunk model for every modality.** A chunk is `(modality, path, location, text)`. Tables and images become text that carries their provenance, so one index and one citation format cover everything.
- **Hybrid over pure vector.** Exact words matter for part numbers, names and column values; character trigrams catch typos. Fusion by rank avoids tuning score scales.
- **Honest about images.** Without a caption an image can only be found by file name; the UI says so instead of pretending.
- **Retrieval, not computation, for tables.** Rows and column statistics are retrieved; the system does not run aggregate queries.

---

## Testing

```bash
python3 -m unittest discover -s tests -t .
```

39 tests: chunking and line ranges; HTML text extraction (scripts dropped); table schema, statistics, ragged and quoted rows; PNG/GIF/JPEG/WebP/SVG dimension parsing and garbage input; secrets redaction at ingest; symlink and outside-reference handling; the captioner hook and its failure containment; per-modality retrieval, typo tolerance, filters and no-match behaviour; the service with a mocked model; and a live HTTP server covering auth, bad requests, the media endpoint (including a symlink swap after ingestion) and Host-header rejection.

---

## Limits and honest caveats

- No PDF, Office or audio support (they need third-party libraries).
- Typo and word-form tolerance only; no synonym understanding without a real embedding model.
- In-memory index; capped file counts and sizes.
- Table questions are answered by retrieving rows and statistics, not by computing aggregates.
- No live-model test in CI; the model path uses a mocked provider.

---

## Extending it

- **Real embeddings:** replace `vectorize` and `cosine` in `index.py`.
- **PDF or Office files:** add a loader in `ingest.py` that returns text with page or sheet locations.
- **Vision captions:** pass `captioner=` to `ingest_folder` (see above).
- **New provider:** return a `(system, prompt) -> str` callable from `llm.make_llm`.

## Related projects

[ai-assistant-platform](https://github.com/akshaydhawan85/ai-assistant-platform) (wires the projects together), [repo-ai-assistant](https://github.com/akshaydhawan85/repo-ai-assistant), [mcp-gateway](https://github.com/akshaydhawan85/mcp-gateway), [agent-harness](https://github.com/akshaydhawan85/agent-harness).

MIT licensed.
