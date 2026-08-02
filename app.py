"""
Semantic Search Engine for PDFs
--------------------------------
Upload PDFs -> extract & chunk text -> embed with Sentence Transformers ->
index with FAISS -> search with natural-language queries.

Run:
    pip install -r requirements.txt
    python app.py
Then open http://localhost:5000
"""

import os
import json
import uuid
import threading

from flask import Flask, request, jsonify, render_template

from pypdf import PdfReader
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

try:
    from pdf2image import convert_from_path
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STORE_DIR = os.path.join(BASE_DIR, "index_store")
INDEX_PATH = os.path.join(STORE_DIR, "faiss.index")
META_PATH = os.path.join(STORE_DIR, "metadata.json")
DOCS_PATH = os.path.join(STORE_DIR, "documents.json")

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, 384-dim, great default
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DIM = 384

CHUNK_WORDS = 150       # words per chunk
CHUNK_OVERLAP = 30      # overlapping words between consecutive chunks

MIN_TEXT_LEN_BEFORE_OCR = 20    # if a page yields less text than this, try OCR
RERANK_CANDIDATE_POOL = 30      # how many FAISS hits to pull before reranking

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STORE_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB per request

_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Lazy-loaded model + on-disk-backed index/metadata
# ---------------------------------------------------------------------------
_model = None
_reranker = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL_NAME)
    return _reranker


def load_index():
    if os.path.exists(INDEX_PATH):
        return faiss.read_index(INDEX_PATH)
    index = faiss.IndexFlatIP(EMBED_DIM)
    return faiss.IndexIDMap(index)


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_index(index):
    faiss.write_index(index, INDEX_PATH)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


_index = load_index()
_metadata = load_json(META_PATH, {})   # {str(vector_id): {doc_id, filename, page, text}}
_documents = load_json(DOCS_PATH, {})  # {doc_id: {filename, num_pages, num_chunks}}
_next_id = max([int(k) for k in _metadata.keys()], default=-1) + 1


# ---------------------------------------------------------------------------
# PDF extraction + chunking
# ---------------------------------------------------------------------------
def ocr_page(pdf_path, page_number):
    """Rasterize a single page and OCR it. page_number is 1-indexed."""
    images = convert_from_path(pdf_path, first_page=page_number, last_page=page_number, dpi=300)
    if not images:
        return ""
    text = pytesseract.image_to_string(images[0])
    return " ".join(text.split())


def extract_pages(pdf_path):
    """Return (pages, ocr_page_count) where pages is a list of (page_number, text),
    1-indexed. Pages with little/no embedded text are OCR'd as a fallback for
    scanned/image-only PDFs, when OCR dependencies are available."""
    reader = PdfReader(pdf_path)
    pages = []
    ocr_count = 0
    for i, page in enumerate(reader.pages):
        page_number = i + 1
        text = page.extract_text() or ""
        text = " ".join(text.split())  # normalize whitespace

        if len(text) < MIN_TEXT_LEN_BEFORE_OCR and OCR_AVAILABLE:
            try:
                ocr_text = ocr_page(pdf_path, page_number)
                if len(ocr_text) > len(text):
                    text = ocr_text
                    ocr_count += 1
            except Exception:
                pass  # fall through with whatever embedded text we had, if any

        if text.strip():
            pages.append((page_number, text))
    return pages, ocr_count


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap)
    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_words]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
    return chunks


def make_snippet(text, query_words, max_len=280):
    """Trim a chunk to a readable snippet, centered on the first query-word hit."""
    lower = text.lower()
    pos = -1
    for w in query_words:
        p = lower.find(w.lower())
        if p != -1:
            pos = p
            break
    if pos == -1:
        return (text[:max_len] + "…") if len(text) > max_len else text
    start = max(0, pos - max_len // 3)
    end = min(len(text), start + max_len)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/documents", methods=["GET"])
def list_documents():
    docs = [
        {"doc_id": doc_id, **info}
        for doc_id, info in sorted(_documents.items(), key=lambda kv: kv[1].get("filename", ""))
    ]
    total_chunks = len(_metadata)
    return jsonify({"documents": docs, "total_chunks": total_chunks, "ocr_available": OCR_AVAILABLE})


@app.route("/api/upload", methods=["POST"])
def upload():
    global _next_id

    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    model = get_model()
    results = []

    with _lock:
        for file in files:
            if not file.filename.lower().endswith(".pdf"):
                results.append({"filename": file.filename, "error": "Not a PDF"})
                continue

            doc_id = uuid.uuid4().hex[:12]
            safe_name = f"{doc_id}_{file.filename}"
            save_path = os.path.join(UPLOAD_DIR, safe_name)
            file.save(save_path)

            try:
                pages, ocr_count = extract_pages(save_path)
            except Exception as e:
                results.append({"filename": file.filename, "error": f"Could not read PDF: {e}"})
                continue

            all_chunks = []       # text
            all_chunk_pages = []  # page number per chunk
            for page_num, text in pages:
                for chunk in chunk_text(text):
                    all_chunks.append(chunk)
                    all_chunk_pages.append(page_num)

            if not all_chunks:
                results.append({"filename": file.filename, "error": "No extractable text (scanned image?)"})
                continue

            embeddings = model.encode(all_chunks, convert_to_numpy=True, show_progress_bar=False)
            embeddings = embeddings.astype("float32")
            faiss.normalize_L2(embeddings)

            ids = np.arange(_next_id, _next_id + len(all_chunks), dtype="int64")
            _index.add_with_ids(embeddings, ids)

            for vec_id, chunk, page_num in zip(ids.tolist(), all_chunks, all_chunk_pages):
                _metadata[str(vec_id)] = {
                    "doc_id": doc_id,
                    "filename": file.filename,
                    "page": page_num,
                    "text": chunk,
                }
            _next_id += len(all_chunks)

            _documents[doc_id] = {
                "filename": file.filename,
                "num_pages": len(pages),
                "num_chunks": len(all_chunks),
                "ocr_pages": ocr_count,
            }

            results.append({
                "filename": file.filename,
                "doc_id": doc_id,
                "num_pages": len(pages),
                "num_chunks": len(all_chunks),
                "ocr_pages": ocr_count,
            })

        save_index(_index)
        save_json(META_PATH, _metadata)
        save_json(DOCS_PATH, _documents)

    return jsonify({"results": results})


@app.route("/api/search", methods=["POST"])
def search():
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    top_k = int(data.get("top_k", 8))

    if not query:
        return jsonify({"error": "Query is empty"}), 400
    if _index.ntotal == 0:
        return jsonify({"results": [], "message": "No documents indexed yet"})

    model = get_model()
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)

    # Pull a wider candidate pool from FAISS, then rerank with a cross-encoder
    # for higher precision than raw embedding similarity alone.
    pool_size = min(max(top_k, RERANK_CANDIDATE_POOL), _index.ntotal)
    scores, ids = _index.search(q_emb, pool_size)
    query_words = [w for w in query.split() if len(w) > 2]

    candidates = []
    for score, vec_id in zip(scores[0].tolist(), ids[0].tolist()):
        if vec_id == -1:
            continue
        meta = _metadata.get(str(vec_id))
        if not meta:
            continue
        candidates.append({"vec_score": float(score), "meta": meta})

    if not candidates:
        return jsonify({"results": []})

    try:
        reranker = get_reranker()
        pairs = [[query, c["meta"]["text"]] for c in candidates]
        rerank_scores = reranker.predict(pairs)
        for c, rs in zip(candidates, rerank_scores):
            c["rerank_score"] = float(rs)
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        score_key = "rerank_score"
    except Exception:
        # Reranker unavailable (e.g. model couldn't download) — fall back to
        # plain vector similarity ordering, which FAISS already gave us.
        score_key = "vec_score"

    results = []
    score_values = [c[score_key] for c in candidates]
    lo, hi = min(score_values), max(score_values)
    spread = hi - lo

    for c in candidates[:top_k]:
        meta = c["meta"]
        raw = c[score_key]
        # Normalize relative to this query's own candidate pool (min-max),
        # since cross-encoder logits are unbounded and not comparable across
        # queries — a raw "-4.4" means nothing on its own, but "72% match
        # relative to the other candidates found" is intuitive.
        match_pct = round(((raw - lo) / spread) * 100) if spread > 1e-9 else 100
        results.append({
            "match_pct": match_pct,
            "raw_score": round(raw, 4),
            "filename": meta["filename"],
            "page": meta["page"],
            "doc_id": meta["doc_id"],
            "snippet": make_snippet(meta["text"], query_words),
        })

    return jsonify({"results": results, "reranked": score_key == "rerank_score"})


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    with _lock:
        if doc_id not in _documents:
            return jsonify({"error": "Document not found"}), 404

        vec_ids_to_remove = [
            int(vec_id) for vec_id, meta in _metadata.items() if meta["doc_id"] == doc_id
        ]
        if vec_ids_to_remove:
            _index.remove_ids(np.array(vec_ids_to_remove, dtype="int64"))
            for vec_id in vec_ids_to_remove:
                _metadata.pop(str(vec_id), None)

        removed_doc = _documents.pop(doc_id)

        # Best-effort cleanup of the stored PDF file on disk.
        for fname in os.listdir(UPLOAD_DIR):
            if fname.startswith(f"{doc_id}_"):
                try:
                    os.remove(os.path.join(UPLOAD_DIR, fname))
                except OSError:
                    pass

        save_index(_index)
        save_json(META_PATH, _metadata)
        save_json(DOCS_PATH, _documents)

    return jsonify({"ok": True, "removed": {"doc_id": doc_id, **removed_doc}})


@app.route("/api/reset", methods=["POST"])
def reset():
    """Wipe the entire index (useful for demos)."""
    global _index, _metadata, _documents, _next_id
    with _lock:
        _index = faiss.IndexIDMap(faiss.IndexFlatIP(EMBED_DIM))
        _metadata = {}
        _documents = {}
        _next_id = 0
        save_index(_index)
        save_json(META_PATH, _metadata)
        save_json(DOCS_PATH, _documents)
    return jsonify({"ok": True})


if __name__ == "__main__":
    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' (first run downloads it)...")
    get_model()
    print("Model ready. Starting server on http://localhost:5000")
    app.run(debug=True, port=5000)