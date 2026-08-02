# Marginalia — Semantic Search over PDFs

Upload PDFs, then search them with natural-language queries instead of exact
keyword matching. Finds the right *passage*, not just the right file.

**Stack:** Sentence Transformers (`all-MiniLM-L6-v2`) for embeddings, FAISS
for the vector index, Flask for the server/UI.

## How it works

1. **Upload** — each PDF is read page by page (`pypdf`). If a page has
   little or no embedded text (a scanned/photographed page), it's
   automatically rasterized and run through Tesseract OCR as a fallback.
   Each page's text is then split into overlapping ~150-word chunks so a
   match can point to a specific passage rather than a whole page.
2. **Embed** — every chunk is encoded into a 384-dim vector with
   `all-MiniLM-L6-v2`, a small, fast, well-regarded general-purpose model.
3. **Index** — vectors are L2-normalized and stored in a FAISS
   `IndexFlatIP` (inner product on normalized vectors = cosine similarity),
   wrapped in an `IndexIDMap` so each vector keeps a stable ID tied to its
   source chunk. Deleting a document removes exactly its vectors via
   `remove_ids`, no full rebuild needed.
4. **Search** — your query is embedded the same way, and FAISS returns the
   ~30 nearest chunks by cosine similarity. Those candidates are then
   **reranked** with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`),
   which reads the query and each passage together for a more accurate
   relevance judgment than embedding similarity alone — the final top-k are
   what's shown, as ranked "index cards" with filename, page number, and
   score.

Everything is persisted to disk (`index_store/faiss.index` +
`index_store/metadata.json`), so your index survives restarts.

### OCR for scanned PDFs

Pages with little or no extractable text are rasterized (`pdf2image`, needs
`poppler`) and OCR'd (`pytesseract`, needs the `tesseract` binary). This
needs two system packages beyond `pip install`:

```bash
# Debian/Ubuntu
sudo apt-get install tesseract-ocr poppler-utils

# macOS
brew install tesseract poppler
```

If they're not installed, the app still works — it just can't extract text
from image-only pages, and the sidebar shows a note saying so. Documents
that used OCR show an "N OCR'd" badge next to their page/chunk count.

### Reranking

The first-pass FAISS search is a fast but fairly blunt cosine-similarity
match. The cross-encoder rerank pass is slower (it scores each of the ~30
candidates individually) but substantially more precise, since it directly
compares the query against each passage's actual wording rather than just
comparing two independent embeddings. If the reranker model isn't
available for some reason, search falls back to plain vector similarity
automatically — you'll see "vector similarity only" in the status line.

### Deleting documents

Each document in the sidebar has a small "×" button. Removing a document
deletes its vectors from the FAISS index, its chunks from the metadata
store, and its saved PDF file — no need to clear and re-index everything.

## Screenshots

> Drop your images into a `screenshots/` folder next to this README, named
> to match below (or update the paths/captions to whatever you used).

### Uploading and indexing a document
![Upload panel](screenshots/upload.png)

### Search results with match scores
![Search results](screenshots/search-results.png)

### OCR fallback on a scanned page
![OCR example](screenshots/ocr-example.png)

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000**.

> First run downloads the embedding model (~90MB) from Hugging Face, so you
> need internet access once. After that it's cached locally and the app
> works fully offline.

## Using it

- Drag PDFs onto the left panel (or click to browse) — they're chunked and
  indexed automatically.
- Type a question or phrase in the search bar and hit Enter.
- Each result card shows the source file, page number, a match percentage
  (relative to the other passages found for that query, with the raw score
  available on hover), and the matching passage.
- "clear all" wipes the index if you want to start fresh.

## Scaling it up

This is built to be a solid, correct starting point, not a toy. If you
outgrow it:

- **More documents**: swap `IndexFlatIP` for an approximate index like
  `IndexIVFFlat` or `IndexHNSWFlat` once you have hundreds of thousands of
  chunks — flat search is exact but linear in size.
- **Bigger/domain-specific embeddings**: swap `all-MiniLM-L6-v2` for a
  larger model (e.g. `all-mpnet-base-v2`) or a domain-tuned one (legal,
  medical, code) if quality matters more than speed.
- **Persistence at scale**: move metadata from a JSON file to SQLite/Postgres
  once you have many thousands of chunks.
- **Chroma instead of FAISS**: if you'd rather not manage index files
  yourself, ChromaDB wraps a similar flow with built-in persistence and
  metadata filtering — swap-in replacement for the vector store layer.

## Project structure

```
app.py                  Flask app: PDF parsing, chunking, FAISS index, API
templates/index.html    Web UI (upload + search + results)
requirements.txt        Dependencies
uploads/                Saved PDF files (created at runtime)
index_store/            Persisted FAISS index + metadata (created at runtime)
screenshots/            README images (add your own)
```