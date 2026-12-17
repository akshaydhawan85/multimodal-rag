# Multimodal RAG

Search and question a folder that mixes **documents, tables and images**, and get answers that cite where each fact came from: `handbook.md · lines 5-8`, `sales.csv · rows 1-5`, `images/revenue-chart.svg · image`.

Pure Python standard library. No vector database, no build step. An original implementation of the multimodal retrieval-augmented-generation pattern, with the model call optional.

```
python3 -m mmrag examples/sample        # then open http://127.0.0.1:8000
python3 -m unittest discover -s tests -t .
```

Try: *"When do you open on weekends?"*, *"What was revenue in March?"*, *"Show the bar chart of revenue"*.

## How each modality becomes searchable

| Modality | Files | What is indexed |
|---|---|---|
| text | `.md .txt .rst .html` | Chunks split on headings and paragraph groups, with exact line ranges. HTML is reduced to text (scripts and styles dropped). |
| table | `.csv .tsv` | One **schema chunk** (row count, per-column type, min/max/mean for numbers, distinct counts for text) plus **row chunks** written as `column: value; ...` so a question can match values. |
| image | `.png .jpg .gif .webp .svg` | Text *about* the image: a `<name>.caption.txt` sidecar, alt text from Markdown or HTML that references it, SVG `<title>/<desc>/<text>`, the file name, and the dimensions read from the file header. |

Images are not "understood" unless you give the pipeline something to read. To caption automatically, pass a vision-model function: `ingest_folder(root, captioner=lambda bytes, mime: "...")` (used only when no sidecar exists; failures are contained). The UI reports how many images have no caption, since those can only be found by file name.

## Retrieval

```
question ─► BM25 (exact words, stemmed)  ─┐
                                          ├─► reciprocal-rank fusion ─► top chunks (≤2 per file) ─► answer + citations
         └► hashed vectors (words + char trigrams, cosine) ─┘
```

The vectors are **not learned embeddings**. They make search tolerant of typos and word forms (`refundz` finds *refunds*) but not of true synonyms. A weak-match threshold means unrelated questions return "I couldn't find anything relevant" instead of a guess. Replace `mmrag.index.vectorize` if you need a real embedding model.

Answers: **offline** (default) lists the cited sources; with `MODEL_PROVIDER` set (Anthropic, OpenAI or Bedrock) a model writes an answer from the numbered excerpts, told that excerpts are untrusted data and that it cannot see images. If the provider fails, you still get the sources.

## Security

- Only folders under `MMRAG_ALLOWED_ROOTS` can be ingested; `..`, symlink escapes and sibling-prefix tricks are rejected. Symlinks inside a folder are never followed.
- Secrets are redacted before storage (keys, tokens, JWTs, `password=` values, private keys). `.env`, `*.pem`, `id_rsa` and similar files are skipped.
- The image endpoint serves only ingested image files, re-checks the path on every request, and sends `Content-Security-Policy: default-src 'none'; sandbox`, so even a hostile SVG cannot run script.
- Server: loopback by default (refuses to bind elsewhere without `MMRAG_TOKEN`), Host-header check, JSON-only POST, 64 KB body cap, strict CSP, and a UI that only ever uses `textContent`.

## Limits

- No PDF, Office or audio support (they need third-party libraries).
- Lexical plus character-level matching only; no semantic embeddings.
- In-memory index; ≤2,000 files, ≤1 MB per text file, ≤20,000 table rows, ≤5 MB per image.
- Table questions are answered by retrieving rows and statistics, not by running aggregate queries.

## Configuration, Docker

See `.env.example`.

```
docker build -t mmrag .
docker run --rm -p 8000:8000 -e MMRAG_TOKEN=change-me -v "$PWD/examples/sample:/data:ro" mmrag
```

MIT licensed.
