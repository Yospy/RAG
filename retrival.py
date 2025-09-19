"""Retrieval over the JSONL vector store.

This module loads the on-disk store created by vector_ops.py and performs
exact cosine-similarity search over chunk embeddings. It optionally expands
top hits with neighboring chunks and groups results by document, attaching
summaries and source paths.

All retrieval code lives here (single file), per request.

Files expected under the store directory (default: vector_store/):
- metadata.json      -> store-wide config (embedding model, dims)
- docs.jsonl         -> one record per document (summary, source path)
- chunks.jsonl       -> one record per chunk (text + embedding)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, List, Dict, Tuple, TYPE_CHECKING

# Reuse key loading from existing helper
from text_extractor import load_openai_key
from vector_ops import index_path

if TYPE_CHECKING:  # pragma: no cover - type checking only
    import hnswlib
    import numpy as np
    import faiss


# ----------------------------
# Constants and schema
# ----------------------------

DEFAULT_STORE_DIR = "vector_store"
DOCS_FILENAME = "docs.jsonl"
CHUNKS_FILENAME = "chunks.jsonl"
METADATA_FILENAME = "metadata.json"
CACHE_DIRNAME = "cache"
QUERY_CACHE_FILENAME = "queries.jsonl"
ANSWER_CACHE_FILENAME = "answers.jsonl"

ANN_DIRNAME = "ann"
ANN_INDEX_FILENAME = "hnsw.index"
ANN_META_FILENAME = "ann_meta.json"
ANN_EMBEDDINGS_FILENAME = "embeddings.npy"
ANN_LABELS_FILENAME = "labels.npy"
ANN_DOC_CHUNKS_FILENAME = "doc_chunks.json"

DEFAULT_ANN_M = 32
DEFAULT_ANN_EF_CONSTRUCTION = 400
DEFAULT_ANN_EF_SEARCH = 128
DEFAULT_ANN_CANDIDATE_MULTIPLIER = 8
DEFAULT_ANN_MIN_SIZE = 20

FAISS_DIRNAME = "faiss"
FAISS_INDEX_FILENAME = "faiss.index"
FAISS_META_FILENAME = "faiss_meta.json"
FAISS_LABELS_FILENAME = "faiss_labels.npy"
FAISS_DOC_CHUNKS_FILENAME = "faiss_doc_chunks.json"

DEFAULT_FAISS_M = 32
DEFAULT_FAISS_EF_CONSTRUCTION = 200
DEFAULT_FAISS_EF_SEARCH = 80
DEFAULT_FAISS_MIN_SIZE = 20


# ----------------------------
# Errors
# ----------------------------


class MissingDependencyError(ImportError):
    """Raised when a required third-party dependency is unavailable."""


class StoreValidationError(RuntimeError):
    """Raised when the on-disk store fails validation checks."""


# ----------------------------
# Dataclasses
# ----------------------------


@dataclass
class StoreMetadata:
    schema_version: str
    embedding_model: str
    dims: int
    created_at: str


@dataclass
class DocRecord:
    doc_id: str
    source_path: str
    source_mtime: float
    created_at: str
    summary: str
    embedding_model: str
    chunk_count: int
    content_hash: str


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    chunk_start: int
    chunk_end: int
    text: str
    embedding: List[float]
    embedding_model: str


# ----------------------------
# JSON helpers
# ----------------------------


def _store_paths(base: Path) -> tuple[Path, Path, Path]:
    return base / METADATA_FILENAME, base / DOCS_FILENAME, base / CHUNKS_FILENAME


def _cache_paths(base: Path) -> tuple[Path, Path, Path]:
    cache_dir = base / CACHE_DIRNAME
    return cache_dir, cache_dir / QUERY_CACHE_FILENAME, cache_dir / ANSWER_CACHE_FILENAME


def _read_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return []

    def _iter():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    return _iter()


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")


def _load_metadata(path: Path) -> StoreMetadata:
    if not path.exists():
        raise StoreValidationError(f"Missing metadata file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("schema_version", "embedding_model", "dims")
    for k in required:
        if k not in data:
            raise StoreValidationError(f"metadata.json missing key: {k}")
    return StoreMetadata(
        schema_version=str(data["schema_version"]),
        embedding_model=str(data["embedding_model"]),
        dims=int(data["dims"]),
        created_at=str(data.get("created_at", "")),
    )


def _load_docs(path: Path) -> Dict[str, DocRecord]:
    id_to_doc: Dict[str, DocRecord] = {}
    for rec in _read_jsonl(path):
        try:
            d = DocRecord(
                doc_id=str(rec["doc_id"]),
                source_path=str(rec.get("source_path", "")),
                source_mtime=float(rec.get("source_mtime", 0.0)),
                created_at=str(rec.get("created_at", "")),
                summary=str(rec.get("summary", "")),
                embedding_model=str(rec.get("embedding_model", "")),
                chunk_count=int(rec.get("chunk_count", 0)),
                content_hash=str(rec.get("content_hash", "")),
            )
            id_to_doc[d.doc_id] = d
        except Exception as exc:
            raise StoreValidationError(f"Invalid doc record in {path}: {exc}") from exc
    return id_to_doc


def _load_chunks(path: Path, *, dims: int) -> Tuple[List[ChunkRecord], List[List[float]]]:
    rows: List[ChunkRecord] = []
    vectors: List[List[float]] = []
    for rec in _read_jsonl(path):
        try:
            emb = rec.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise ValueError("embedding missing or not a list")
            if len(emb) != dims:
                raise ValueError(f"embedding dims {len(emb)} != expected {dims}")
            row = ChunkRecord(
                chunk_id=str(rec["chunk_id"]),
                doc_id=str(rec["doc_id"]),
                chunk_index=int(rec.get("chunk_index", 0)),
                chunk_start=int(rec.get("chunk_start", 0)),
                chunk_end=int(rec.get("chunk_end", 0)),
                text=str(rec.get("text", "")),
                embedding=emb,
                embedding_model=str(rec.get("embedding_model", "")),
            )
            rows.append(row)
            vectors.append(emb)
        except Exception as exc:
            raise StoreValidationError(f"Invalid chunk record in {path}: {exc}") from exc
    return rows, vectors


# ----------------------------
# Embedding backend (OpenAI via LlamaIndex)
# ----------------------------


def _lazy_openai_embedder(model: str):
    try:
        from llama_index.embeddings.openai import OpenAIEmbedding  # type: ignore
    except ImportError as exc:  # pragma: no cover - only hit when dependency missing
        raise MissingDependencyError(
            "llama-index is required for retrieval embeddings. Install it via 'pip install llama-index'."
        ) from exc
    return OpenAIEmbedding(model=model)


_EMBED_CACHE_LOADED: bool = False
_EMBED_CACHE: Dict[str, List[float]] = {}


def _load_embed_cache(cache_file: Path) -> None:
    global _EMBED_CACHE_LOADED, _EMBED_CACHE
    if _EMBED_CACHE_LOADED:
        return
    _EMBED_CACHE = {}
    for rec in _read_jsonl(cache_file):
        key = str(rec.get("key", ""))
        vec = rec.get("embedding")
        if key and isinstance(vec, list):
            _EMBED_CACHE[key] = vec  # type: ignore[assignment]
    _EMBED_CACHE_LOADED = True


def _sha256_hex(s: str) -> str:
    import hashlib
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def embed_query(
    query: str,
    *,
    model: str,
    env_path: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> List[float]:
    if not query.strip():
        raise ValueError("Query is empty")
    # Cache lookup
    cache_key = _sha256_hex(f"{model}|{query}")
    cache_file: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / QUERY_CACHE_FILENAME
        _load_embed_cache(cache_file)
        if cache_key in _EMBED_CACHE:
            return _EMBED_CACHE[cache_key]

    # Ensure key is present for OpenAI backend and compute embedding
    load_openai_key(env_path)
    embedder = _lazy_openai_embedder(model)
    vec = embedder.get_text_embedding(query)

    # Persist to cache
    if cache_file is not None:
        rec = {"key": cache_key, "model": model, "query": query, "embedding": vec}
        _append_jsonl(cache_file, rec)
        _EMBED_CACHE[cache_key] = vec
    return vec


# ----------------------------
# LLM answer synthesis (OpenAI via LlamaIndex)
# ----------------------------


def _lazy_openai_llm():
    try:
        from llama_index.core.llms import ChatMessage, MessageRole  # type: ignore
        from llama_index.llms.openai import OpenAI  # type: ignore
    except ImportError as exc:  # pragma: no cover - only hit when dependency missing
        raise MissingDependencyError(
            "llama-index is required for answer generation. Install it via 'pip install llama-index'."
        ) from exc
    return OpenAI, ChatMessage, MessageRole


def _compose_context_block(results: List[dict], *, max_docs: int = 2, max_chunks_per_doc: int = 8, max_total_chars: int = 6000) -> tuple[str, List[tuple[int, str, int]]]:
    """Build a compact text block with numbered sources and return a citation map.

    Returns (context_text, citations) where citations is a list of tuples
    (source_id, path, chunk_index).
    """
    lines: List[str] = []
    citations: List[tuple[int, str, int]] = []
    used_chars = 0

    docs = results[:max_docs]
    source_id = 1
    for doc in docs:
        path = str(doc.get("source_path", ""))
        summary = str(doc.get("summary", ""))
        if summary:
            summary_line = f"[Doc {source_id}] {path}\nSummary: {summary}"
        else:
            summary_line = f"[Doc {source_id}] {path}"
        if used_chars + len(summary_line) > max_total_chars:
            break
        lines.append(summary_line)
        used_chars += len(summary_line)

        chunks = doc.get("chunks", [])[:max_chunks_per_doc]
        for ch in chunks:
            idx = int(ch.get("chunk_index", 0))
            txt = str(ch.get("text", ""))
            header = f"[{source_id}] chunk={idx}"
            piece = f"{header}\n{txt}"
            if used_chars + len(piece) > max_total_chars:
                # try adding a truncated tail of the chunk to respect limits
                remaining = max_total_chars - used_chars
                if remaining <= 0:
                    break
                piece = f"{header}\n{txt[:max(0, remaining)]}"
            lines.append(piece)
            used_chars += len(piece)
            citations.append((source_id, path, idx))
            if used_chars >= max_total_chars:
                break
        source_id += 1
        if used_chars >= max_total_chars:
            break

    return "\n\n".join(lines), citations


_ANS_CACHE_LOADED: bool = False
_ANS_CACHE: Dict[str, dict] = {}


def _utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ann_paths(base: Path) -> Dict[str, Path]:
    ann_dir = base / ANN_DIRNAME
    return {
        "dir": ann_dir,
        "index": ann_dir / ANN_INDEX_FILENAME,
        "meta": ann_dir / ANN_META_FILENAME,
        "embeddings": ann_dir / ANN_EMBEDDINGS_FILENAME,
        "labels": ann_dir / ANN_LABELS_FILENAME,
        "doc_chunks": ann_dir / ANN_DOC_CHUNKS_FILENAME,
    }


def _faiss_paths(base: Path) -> Dict[str, Path]:
    faiss_dir = base / FAISS_DIRNAME
    return {
        "dir": faiss_dir,
        "index": faiss_dir / FAISS_INDEX_FILENAME,
        "meta": faiss_dir / FAISS_META_FILENAME,
        "labels": faiss_dir / FAISS_LABELS_FILENAME,
        "doc_chunks": faiss_dir / FAISS_DOC_CHUNKS_FILENAME,
    }


def _clear_index_cache() -> None:
    _INDEX_CACHE.clear()


def _clear_ann_cache() -> None:
    _ANN_CACHE.clear()


def _clear_faiss_cache() -> None:
    _FAISS_CACHE.clear()


def _set_faiss_ef(index: object, target_ef: int) -> None:
    base = getattr(index, "base_index", index)
    try:
        hnsw = base.hnsw  # type: ignore[attr-defined]
    except AttributeError:
        return
    hnsw.efSearch = max(int(target_ef), 16)


def build_faiss_index(
    store_dir: Path | str,
    *,
    force: bool = False,
    m: int = DEFAULT_FAISS_M,
    ef_construction: int = DEFAULT_FAISS_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_FAISS_EF_SEARCH,
    min_size: int = DEFAULT_FAISS_MIN_SIZE,
) -> dict:
    """Build or rebuild the FAISS HNSW index from the on-disk chunk store."""

    try:
        import numpy as np  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise MissingDependencyError(
            "numpy is required to build the FAISS index. Install it via 'pip install numpy'."
        ) from exc

    try:
        import faiss  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise MissingDependencyError(
            "faiss is required for FAISS-based retrieval. Install it via 'pip install faiss-cpu'."
        ) from exc

    base = Path(store_dir)
    index = load_index(base)
    chunk_count = len(index.rows)
    if chunk_count == 0:
        raise StoreValidationError("Cannot build FAISS index: no chunks have been indexed yet.")

    if chunk_count < min_size and not force:
        paths = _faiss_paths(base)
        for path_key in ("index", "meta", "labels", "doc_chunks"):
            p = paths[path_key]
            if p.exists():
                p.unlink()
        _clear_faiss_cache()
        return {
            "status": "skipped",
            "reason": f"chunk_count {chunk_count} < min_size {min_size}",
        }

    paths = _faiss_paths(base)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    embeddings = np.asarray(index.embeddings_normed, dtype=np.float32)
    ids = np.arange(chunk_count, dtype=np.int64)

    metric = getattr(faiss, "METRIC_INNER_PRODUCT", 0)
    base_index = faiss.IndexHNSWFlat(index.meta.dims, int(m), metric)
    base_index.hnsw.efConstruction = max(int(ef_construction), 16)
    base_index.hnsw.efSearch = max(int(ef_search), 16)
    faiss_index = faiss.IndexIDMap2(base_index)
    faiss_index.add_with_ids(embeddings, ids)

    base_ref = getattr(faiss_index, "base_index", faiss_index)
    if hasattr(base_ref, "hnsw"):
        base_ref.hnsw.efSearch = max(int(ef_search), 16)

    faiss.write_index(faiss_index, str(paths["index"]))
    np.save(paths["labels"], ids)

    doc_chunks: Dict[str, List[int]] = {}
    for pos, row in enumerate(index.rows):
        doc_chunks.setdefault(row.doc_id, []).append(int(pos))
    paths["doc_chunks"].write_text(json.dumps(doc_chunks, indent=2), encoding="utf-8")

    meta_payload = {
        "version": 1,
        "space": "cosine",
        "dims": index.meta.dims,
        "size": chunk_count,
        "m": int(m),
        "ef_construction": int(ef_construction),
        "ef_search": int(ef_search),
        "min_size": int(min_size),
        "created_at": _utc_now_iso(),
    }
    paths["meta"].write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    _clear_faiss_cache()

    return {
        "status": "built",
        "chunk_count": chunk_count,
        "path": str(paths["index"]),
    }


def build_ann_index(
    store_dir: Path | str,
    *,
    force: bool = False,
    m: int = DEFAULT_ANN_M,
    ef_construction: int = DEFAULT_ANN_EF_CONSTRUCTION,
    ef_search: int = DEFAULT_ANN_EF_SEARCH,
    min_size: int = DEFAULT_ANN_MIN_SIZE,
) -> dict:
    """Build or rebuild the ANN index from the on-disk chunk store."""

    try:
        import numpy as np  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise MissingDependencyError(
            "numpy is required to build the ANN index. Install it via 'pip install numpy'."
        ) from exc

    try:
        import hnswlib  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise MissingDependencyError(
            "hnswlib is required for ANN retrieval. Install it via 'pip install hnswlib'."
        ) from exc

    base = Path(store_dir)
    index = load_index(base)
    chunk_count = len(index.rows)
    if chunk_count == 0:
        raise StoreValidationError("Cannot build ANN index: no chunks have been indexed yet.")

    if chunk_count < min_size and not force:
        # Too few chunks to justify ANN; clean up existing index if any.
        paths = _ann_paths(base)
        for path_key in ("index", "meta", "embeddings", "labels", "doc_chunks"):
            p = paths[path_key]
            if p.exists():
                p.unlink()
        _clear_ann_cache()
        return {
            "status": "skipped",
            "reason": f"chunk_count {chunk_count} < min_size {min_size}",
        }

    paths = _ann_paths(base)
    paths["dir"].mkdir(parents=True, exist_ok=True)

    embeddings = np.asarray(index.embeddings_normed, dtype=np.float32)
    labels = np.arange(chunk_count, dtype=np.int32)

    max_elements = max(int(chunk_count * 1.5) + 32, chunk_count)

    ann_index = hnswlib.Index(space="cosine", dim=index.meta.dims)
    ann_index.init_index(max_elements=max_elements, ef_construction=ef_construction, M=m)
    ann_index.add_items(embeddings, labels)
    ann_index.set_ef(max(ef_search, 16))

    # Persist artifacts
    np.save(paths["embeddings"], embeddings)
    np.save(paths["labels"], labels)
    ann_index.save_index(str(paths["index"]))

    doc_chunks: Dict[str, List[int]] = {}
    for pos, row in enumerate(index.rows):
        doc_chunks.setdefault(row.doc_id, []).append(int(pos))
    paths["doc_chunks"].write_text(json.dumps(doc_chunks, indent=2), encoding="utf-8")

    meta_payload = {
        "version": 1,
        "space": "cosine",
        "dims": index.meta.dims,
        "size": chunk_count,
        "m": m,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
        "max_elements": max_elements,
        "min_size": min_size,
        "created_at": _utc_now_iso(),
    }
    paths["meta"].write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    _clear_ann_cache()

    return {
        "status": "built",
        "chunk_count": chunk_count,
        "max_elements": max_elements,
        "path": str(paths["index"]),
    }


def _load_faiss_resources(
    store_dir: Path | str,
    *,
    ef_search: Optional[int] = None,
) -> Optional[FaissResources]:
    base = Path(store_dir)
    cached = _FAISS_CACHE.get(base)
    target_ef = ef_search or 0
    if cached is not None:
        if target_ef:
            _set_faiss_ef(cached.index, target_ef)
        else:
            _set_faiss_ef(cached.index, int(cached.meta.get("ef_search", DEFAULT_FAISS_EF_SEARCH)))
        return cached

    paths = _faiss_paths(base)
    if not paths["index"].exists() or not paths["meta"].exists():
        return None

    try:
        import faiss  # type: ignore
    except ImportError:
        return None

    meta_payload = json.loads(paths["meta"].read_text(encoding="utf-8"))
    dims = int(meta_payload.get("dims", 0))
    if dims <= 0:
        return None

    try:
        index_obj = faiss.read_index(str(paths["index"]))
    except Exception:
        return None

    desired_ef = target_ef or int(meta_payload.get("ef_search", DEFAULT_FAISS_EF_SEARCH))
    _set_faiss_ef(index_obj, desired_ef)

    try:
        import numpy as np  # type: ignore
        label_array = np.load(paths["labels"]).astype(np.int64)
    except Exception:
        label_array = []

    label_to_row = {int(label): int(label) for label in label_array}
    if not label_to_row and hasattr(index_obj, "ntotal"):
        label_to_row = {i: i for i in range(int(getattr(index_obj, "ntotal", 0)))}

    if paths["doc_chunks"].exists():
        doc_chunks_raw = json.loads(paths["doc_chunks"].read_text(encoding="utf-8"))
        doc_chunks = {str(k): [int(x) for x in v] for k, v in doc_chunks_raw.items()}
    else:
        doc_chunks = {}

    resources = FaissResources(
        store_dir=base,
        index=index_obj,
        label_to_row=label_to_row,
        meta=meta_payload,
        doc_chunks=doc_chunks,
    )
    _FAISS_CACHE[base] = resources
    return resources


def _load_ann_resources(
    store_dir: Path | str,
    *,
    ef_search: Optional[int] = None,
) -> Optional[ANNResources]:
    base = Path(store_dir)
    cached = _ANN_CACHE.get(base)
    target_ef = ef_search or 0
    if cached is not None:
        cached.index.set_ef(max(cached.meta.get("ef_search", DEFAULT_ANN_EF_SEARCH), target_ef, 16))
        return cached

    paths = _ann_paths(base)
    if not paths["index"].exists() or not paths["meta"].exists():
        return None

    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None

    try:
        import hnswlib  # type: ignore
    except ImportError:
        return None

    meta_payload = json.loads(paths["meta"].read_text(encoding="utf-8"))
    dims = int(meta_payload.get("dims", 0))
    if dims <= 0:
        return None

    embeddings = np.load(paths["embeddings"], mmap_mode="r")
    if embeddings.shape[1] != dims:
        return None

    ann_index = hnswlib.Index(space=str(meta_payload.get("space", "cosine")), dim=dims)
    ann_index.load_index(str(paths["index"]))
    ann_index.set_ef(max(int(meta_payload.get("ef_search", DEFAULT_ANN_EF_SEARCH)), target_ef, 16))

    label_array = np.load(paths["labels"]).astype(np.int64)
    label_to_row = {int(label): int(label) for label in label_array}

    if paths["doc_chunks"].exists():
        doc_chunks_raw = json.loads(paths["doc_chunks"].read_text(encoding="utf-8"))
        doc_chunks = {str(k): [int(x) for x in v] for k, v in doc_chunks_raw.items()}
    else:
        doc_chunks = {}

    resources = ANNResources(
        store_dir=base,
        index=ann_index,
        embeddings=embeddings,
        label_to_row=label_to_row,
        meta=meta_payload,
        doc_chunks=doc_chunks,
    )
    _ANN_CACHE[base] = resources
    return resources


def _search_with_faiss(
    q_norm: List[float],
    resources: FaissResources,
    *,
    k: int,
) -> List[SearchHit]:
    if k <= 0:
        return []

    try:
        import numpy as np  # type: ignore
    except ImportError:
        return []

    query = np.asarray([q_norm], dtype=np.float32)
    try:
        scores, labels = resources.index.search(query, k)
    except Exception:
        return []

    hits: List[SearchHit] = []
    score_row = scores[0] if len(scores) else []
    label_row = labels[0] if len(labels) else []
    for score, label in zip(score_row, label_row):
        label_int = int(label)
        if label_int < 0:
            continue
        pos = resources.label_to_row.get(label_int)
        if pos is None:
            continue
        hits.append(SearchHit(pos=pos, score=float(score)))
    return hits


def _search_with_ann(
    q_norm: List[float],
    ann: ANNResources,
    *,
    k: int,
    candidate_multiplier: int = DEFAULT_ANN_CANDIDATE_MULTIPLIER,
) -> Optional[List[SearchHit]]:
    try:
        import numpy as np  # type: ignore
    except ImportError:
        return None

    if k <= 0:
        return []

    total = max(len(ann.label_to_row), 0)
    if total == 0:
        return None

    candidate_k = min(total, max(k * candidate_multiplier, k))
    if candidate_k <= 0:
        return None

    q_vec = np.asarray(q_norm, dtype=np.float32)

    labels_arr, distances_arr = ann.index.knn_query(q_vec, k=candidate_k)
    if labels_arr.size == 0:
        return None

    labels = labels_arr[0]
    distances = distances_arr[0]

    candidate_rows: List[int] = []
    seen_rows = set()
    for label in labels:
        row_idx = ann.label_to_row.get(int(label))
        if row_idx is None or row_idx in seen_rows:
            continue
        seen_rows.add(row_idx)
        candidate_rows.append(row_idx)

    if not candidate_rows:
        return None

    matrix = ann.embeddings[candidate_rows]
    scores = matrix @ q_vec

    k_eff = min(k, scores.shape[0])
    if k_eff <= 0:
        return []

    top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
    hits = [SearchHit(pos=int(candidate_rows[i]), score=float(scores[i])) for i in top_idx]
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits


def _load_answer_cache(cache_file: Path) -> None:
    global _ANS_CACHE_LOADED, _ANS_CACHE
    if _ANS_CACHE_LOADED:
        return
    _ANS_CACHE = {}
    for rec in _read_jsonl(cache_file):
        key = str(rec.get("key", ""))
        if key:
            _ANS_CACHE[key] = rec
    _ANS_CACHE_LOADED = True


def generate_answer(
    query: str,
    results: dict,
    *,
    env_path: Optional[Path] = None,
    model: str = "gpt-4o-mini",
    cache_dir: Optional[Path] = None,
    max_docs: int = 1,
    max_chunks_per_doc: int = 8,
    max_total_context_chars: int = 6000,
    system_prompt: str = (
        "You are a precise assistant. Answer the user's question strictly using "
        "the provided context chunks. If the answer is not contained in the context, "
        "say you don't know. When using information, add bracket citations like [1], [2] "
        "matching the source numbers in the context. Keep answers concise but complete."
    ),
) -> tuple[str, List[tuple[int, str, int]]]:
    """Synthesize an answer from retrieval results using an LLM.

    Returns (answer_text, citations), where citations are (source_id, path, chunk_index).
    """
    load_openai_key(env_path)
    OpenAI, ChatMessage, MessageRole = _lazy_openai_llm()

    ctx_text, citations = _compose_context_block(
        results.get("results", []),
        max_docs=max_docs,
        max_chunks_per_doc=max_chunks_per_doc,
        max_total_chars=max_total_context_chars,
    )

    if not ctx_text.strip():
        return (
            "I don't have any indexed context to answer this. Please index documents first.",
            [],
        )

    # Answer cache lookup keyed by query + context signature + model + system
    cache_file: Optional[Path] = None
    cache_key = _sha256_hex("|".join([
        "ans", model, system_prompt, query.strip(), _sha256_hex(ctx_text)
    ]))
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / ANSWER_CACHE_FILENAME
        _load_answer_cache(cache_file)
        if cache_key in _ANS_CACHE:
            rec = _ANS_CACHE[cache_key]
            ans = str(rec.get("answer", ""))
            cits = rec.get("citations", [])
            parsed: List[tuple[int, str, int]] = []
            for item in cits:
                try:
                    sid = int(item[0])
                    path = str(item[1])
                    idx = int(item[2])
                    parsed.append((sid, path, idx))
                except Exception:
                    continue
            return ans, parsed

    llm = OpenAI(model=model, temperature=0)
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
        ChatMessage(
            role=MessageRole.USER,
            content=(
                "Question:\n" + query.strip() + "\n\n" +
                "Context (numbered sources below):\n" + ctx_text
            ),
        ),
    ]
    resp = llm.chat(messages)
    message = getattr(resp, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if not content:
        content = getattr(resp, "text", None)
    if not content:
        content = "(No answer returned by the model)"
    answer = content.strip()

    # Persist to cache
    if cache_file is not None:
        rec = {
            "key": cache_key,
            "model": model,
            "query": query,
            "context_hash": _sha256_hex(ctx_text),
            "system": system_prompt,
            "answer": answer,
            "citations": citations,
        }
        _append_jsonl(cache_file, rec)
        _ANS_CACHE[cache_key] = rec

    return answer, citations


# ----------------------------
# Math helpers (cosine similarity)
# ----------------------------


def _l2_norm(vec: List[float]) -> float:
    return math.sqrt(sum((x * x) for x in vec)) or 1.0


def _normalize(vec: List[float]) -> List[float]:
    n = _l2_norm(vec)
    return [x / n for x in vec]


def _dot(a: List[float], b: List[float]) -> float:
    # assumes same length
    return sum(x * y for x, y in zip(a, b))


def _cosine_scores(q_norm: List[float], matrix_normed: List[List[float]]) -> List[float]:
    """Compute cosine similarities. Uses NumPy fast-path if available."""
    try:
        import numpy as np  # type: ignore
        A = np.asarray(matrix_normed, dtype=np.float32)
        q = np.asarray(q_norm, dtype=np.float32)
        scores = A @ q  # [N]
        return scores.tolist()
    except Exception:
        return [_dot(q_norm, v) for v in matrix_normed]


# ----------------------------
# Building an in-memory index
# ----------------------------


@dataclass
class InMemoryIndex:
    meta: StoreMetadata
    id_to_doc: Dict[str, DocRecord]
    rows: List[ChunkRecord]
    embeddings_normed: List[List[float]]
    # Fast access for neighbor expansion: doc_id -> {chunk_index -> global_row_pos}
    doc_to_positions: Dict[str, Dict[int, int]]


@dataclass
class ANNResources:
    store_dir: Path
    index: "hnswlib.Index"
    embeddings: "np.ndarray"
    label_to_row: Dict[int, int]
    meta: dict
    doc_chunks: Dict[str, List[int]]


# Global caches so we pay the disk cost once per process.
_INDEX_CACHE: Dict[Path, InMemoryIndex] = {}
_ANN_CACHE: Dict[Path, ANNResources] = {}
_FAISS_CACHE: Dict[Path, "FaissResources"] = {}


@dataclass
class FaissResources:
    store_dir: Path
    index: "faiss.Index"
    label_to_row: Dict[int, int]
    meta: dict
    doc_chunks: Dict[str, List[int]]


def load_index(store_dir: Path | str) -> InMemoryIndex:
    base = Path(store_dir)
    cached = _INDEX_CACHE.get(base)
    if cached is not None:
        return cached
    meta_path, docs_path, chunks_path = _store_paths(base)
    meta = _load_metadata(meta_path)
    id_to_doc = _load_docs(docs_path)
    rows, vectors = _load_chunks(chunks_path, dims=meta.dims)
    embeddings_normed = [_normalize(v) for v in vectors]

    doc_to_positions: Dict[str, Dict[int, int]] = {}
    for pos, r in enumerate(rows):
        m = doc_to_positions.setdefault(r.doc_id, {})
        # For duplicate chunk_index (shouldn't happen), keep the first
        if r.chunk_index not in m:
            m[r.chunk_index] = pos

    index = InMemoryIndex(
        meta=meta,
        id_to_doc=id_to_doc,
        rows=rows,
        embeddings_normed=embeddings_normed,
        doc_to_positions=doc_to_positions,
    )
    _INDEX_CACHE[base] = index
    return index


# ----------------------------
# Retrieval core
# ----------------------------


@dataclass
class SearchHit:
    pos: int  # global row position
    score: float


def search(
    query: str,
    *,
    store_dir: Path | str = DEFAULT_STORE_DIR,
    env_path: Optional[Path] = None,
    k: int = 8,
    neighbor_window: int = 1,
    per_doc_limit: Optional[int] = None,
    max_context_chars: Optional[int] = None,
    backend: str = "auto",
) -> dict:
    """Search chunks by cosine similarity and group results by document.

    Returns a dict with keys:
      - hits: list of base hits [{pos, score}]
      - results: list of documents with merged contexts
      - backend: retrieval backend actually used (faiss | hnswlib | exact)
      - backend_fallback: True if backend fallback to exact was required
    """

    index = load_index(store_dir)

    backend_mode = (backend or "auto").lower()
    valid_backends = {"auto", "faiss", "hnswlib", "ann", "exact"}
    if backend_mode not in valid_backends:
        raise ValueError(f"Unsupported backend '{backend}'. Choose from {sorted(valid_backends)}")

    use_faiss = backend_mode in {"auto", "faiss"}
    use_hnsw = backend_mode in {"auto", "hnswlib", "ann"}
    allow_exact = backend_mode in {"auto", "exact"}

    # Embed query with the same model (with cache)
    cache_dir = Path(store_dir) / CACHE_DIRNAME
    q_vec = embed_query(
        query,
        model=index.meta.embedding_model,
        env_path=env_path,
        cache_dir=cache_dir,
    )
    if len(q_vec) != index.meta.dims:
        raise StoreValidationError(
            f"Query embedding dims {len(q_vec)} != store dims {index.meta.dims}"
        )
    q_norm = _normalize(q_vec)

    base_hits: List[SearchHit] = []
    scores_list: Optional[List[float]] = None
    backend_used: Optional[str] = None
    fallback_used = False

    total_rows = len(index.rows)
    k_eff = min(k, total_rows)

    if use_faiss and k_eff > 0:
        faiss_target_ef = max(DEFAULT_FAISS_EF_SEARCH, k * 4)
        faiss_resources = _load_faiss_resources(store_dir, ef_search=faiss_target_ef)
        if faiss_resources is not None:
            faiss_min = int(faiss_resources.meta.get("min_size", DEFAULT_FAISS_MIN_SIZE))
            if total_rows >= faiss_min:
                faiss_hits = _search_with_faiss(q_norm, faiss_resources, k=k_eff)
                if faiss_hits:
                    base_hits = faiss_hits[:k_eff]
                    backend_used = "faiss"

    if not base_hits and use_hnsw and k_eff > 0:
        ann_target_ef = max(DEFAULT_ANN_EF_SEARCH, k * 4)
        ann = _load_ann_resources(store_dir, ef_search=ann_target_ef)
        if ann is not None:
            ann_min = int(ann.meta.get("min_size", DEFAULT_ANN_MIN_SIZE))
            if total_rows >= ann_min:
                ann_hits = _search_with_ann(q_norm, ann, k=k_eff)
                if ann_hits:
                    base_hits = ann_hits[:k_eff]
                    backend_used = "hnswlib"

    if not base_hits:
        if not allow_exact and backend_mode not in {"auto", "exact"}:
            fallback_used = True
        scores_list = _cosine_scores(q_norm, index.embeddings_normed)
        import heapq

        k_exact = min(k_eff, len(scores_list))
        if k_exact <= 0:
            return {"hits": [], "results": [], "backend": backend_used or "exact", "backend_fallback": fallback_used}
        top = heapq.nlargest(k_exact, range(len(scores_list)), key=lambda i: scores_list[i])
        base_hits = [SearchHit(pos=i, score=scores_list[i]) for i in top]
        backend_used = backend_used or "exact"


    # Optionally enforce per-doc limit among base hits
    if per_doc_limit is not None and per_doc_limit > 0:
        counts: Dict[str, int] = {}
        filtered: List[SearchHit] = []
        for h in base_hits:
            doc_id = index.rows[h.pos].doc_id
            c = counts.get(doc_id, 0)
            if c < per_doc_limit:
                filtered.append(h)
                counts[doc_id] = c + 1
        base_hits = filtered

    score_lookup: Dict[int, float] = {h.pos: h.score for h in base_hits}

    def score_for_pos(pos: int) -> float:
        if pos in score_lookup:
            return score_lookup[pos]
        if scores_list is not None:
            val = scores_list[pos]
        else:
            val = _dot(q_norm, index.embeddings_normed[pos])
        score_lookup[pos] = val
        return val

    # Expand neighbors around each base hit
    selected_positions: Dict[int, float] = {h.pos: h.score for h in base_hits}
    if neighbor_window and neighbor_window > 0:
        for h in base_hits:
            row = index.rows[h.pos]
            positions = index.doc_to_positions.get(row.doc_id, {})
            for delta in range(1, neighbor_window + 1):
                for neighbor_idx in (row.chunk_index - delta, row.chunk_index + delta):
                    pos = positions.get(neighbor_idx)
                    if pos is not None:
                        # score for neighbor can be set as a small decay from base
                        selected_positions.setdefault(pos, score_for_pos(pos))

    # Group selected positions by doc and order by chunk_index
    doc_groups: Dict[str, List[int]] = {}
    for pos in selected_positions.keys():
        r = index.rows[pos]
        doc_groups.setdefault(r.doc_id, []).append(pos)
    for doc_id, positions in doc_groups.items():
        positions.sort(key=lambda p: index.rows[p].chunk_index)

    # Build final results with merged context per doc
    results = []
    for doc_id, positions in doc_groups.items():
        doc = index.id_to_doc.get(doc_id)
        if not doc:
            # Shouldn't happen; skip if missing
            continue

        # Merge adjacent chunks into a single context string, respecting max_context_chars
        merged_chunks = []
        total_chars = 0
        for pos in positions:
            r = index.rows[pos]
            txt = r.text
            if max_context_chars is not None and total_chars >= max_context_chars:
                break
            if max_context_chars is not None:
                remaining = max_context_chars - total_chars
                if remaining <= 0:
                    break
                if len(txt) > remaining:
                    txt = txt[: max(0, remaining)]
            merged_chunks.append({
                "chunk_id": r.chunk_id,
                "chunk_index": r.chunk_index,
                "chunk_start": r.chunk_start,
                "chunk_end": r.chunk_end,
                "text": txt,
                "score": selected_positions.get(pos, 0.0),
            })
            total_chars += len(txt)

        # Aggregate a document-level score: use the strongest hit to reduce bias
        doc_score = 0.0
        for h in base_hits:
            if index.rows[h.pos].doc_id == doc_id:
                if h.score > doc_score:
                    doc_score = h.score

        results.append({
            "doc_id": doc_id,
            "score": doc_score,
            "source_path": doc.source_path,
            "summary": doc.summary,
            "chunks": merged_chunks,
        })

    # Order results by doc_score descending
    results.sort(key=lambda r: r["score"], reverse=True)

    return {
        "hits": [{"pos": h.pos, "score": h.score} for h in base_hits],
        "results": results,
        "backend": backend_used or "exact",
        "backend_fallback": fallback_used,
    }


# ----------------------------
# CLI
# ----------------------------


def _print_result(res: dict, *, limit_docs: Optional[int] = None, limit_chunks_per_doc: Optional[int] = None) -> None:
    backend_name = res.get("backend", "exact")
    if res.get("backend_fallback"):
        print(f"Backend: {backend_name} (fallback to exact)")
    else:
        print(f"Backend: {backend_name}")
    results = res.get("results", [])
    if limit_docs is not None:
        results = results[:limit_docs]
    for i, doc in enumerate(results, start=1):
        print(f"[{i}] score={doc['score']:.4f}")
        print(f"    path: {doc['source_path']}")
        if doc.get("summary"):
            print(f"    summary: {doc['summary']}")
        chunks = doc.get("chunks", [])
        if limit_chunks_per_doc is not None:
            chunks = chunks[:limit_chunks_per_doc]
        for ch in chunks:
            print(f"    - idx={ch['chunk_index']} score={ch['score']:.4f} chars={len(ch['text'])}")
        print()


def _print_answer(answer: str, citations: List[tuple[int, str, int]]) -> None:
    print("Answer:\n" + answer)
    if citations:
        # Print a compact mapping of citation numbers to sources
        # Deduplicate by (source_id, path)
        seen = set()
        mapping: List[tuple[int, str]] = []
        for sid, path, _idx in citations:
            key = (sid, path)
            if key in seen:
                continue
            seen.add(key)
            mapping.append((sid, path))
        mapping.sort(key=lambda x: x[0])
        print("Sources:")
        for sid, path in mapping:
            print(f"  [{sid}] {path}")
    print()


def _cli_index_document(path_str: str) -> None:
    target = Path(path_str).expanduser()
    if not target.exists():
        raise SystemExit(f"Error: file not found: {target}")

    try:
        result = index_path(target, env_path=None, store_dir=DEFAULT_STORE_DIR)
    except Exception as exc:  # pragma: no cover - CLI path
        raise SystemExit(f"Indexing failed: {exc}") from exc

    _clear_index_cache()

    if result.get("skipped"):
        print(
            f"Skipped (already indexed): doc_id={result.get('doc_id')} "
            f"chunks={result.get('chunk_count')}"
        )
    else:
        print(
            f"Indexed: doc_id={result.get('doc_id')} chunks={result.get('chunk_count')} "
            f"store={result.get('store_dir')}"
        )

    try:
        ann_info = build_ann_index(DEFAULT_STORE_DIR)
    except MissingDependencyError as exc:
        print(f"ANN build skipped (missing dependency): {exc}")
    except StoreValidationError as exc:
        print(f"ANN build skipped: {exc}")
    else:
        status = ann_info.get("status")
        if status == "built":
            print(
                f"ANN index rebuilt ({ann_info['chunk_count']} chunks, path={ann_info['path']})"
            )
        else:
            print(f"ANN build: {ann_info}")

    try:
        faiss_info = build_faiss_index(DEFAULT_STORE_DIR)
    except MissingDependencyError as exc:
        print(f"FAISS build skipped (missing dependency): {exc}")
    except StoreValidationError as exc:
        print(f"FAISS build skipped: {exc}")
    else:
        status = faiss_info.get("status")
        if status == "built":
            print(
                f"FAISS index rebuilt ({faiss_info['chunk_count']} chunks, path={faiss_info['path']})"
            )
        else:
            print(f"FAISS build: {faiss_info}")


def main() -> None:
    import sys

    # Simple mode: `python retrival.py "your question"`
    if len(sys.argv) == 2:
        arg = sys.argv[1]
        candidate = Path(arg)
        if candidate.exists() and candidate.is_file():
            _cli_index_document(arg)
            return

        query = arg
        try:
            t0 = time.perf_counter()
            res = search(
                query,
                store_dir=DEFAULT_STORE_DIR,
                env_path=None,
                k=8,
                neighbor_window=1,
                per_doc_limit=2,
                max_context_chars=12000,
            )
            t1 = time.perf_counter()
            # Generate answer from top contexts by default in simple mode
            ans, cites = generate_answer(
                query,
                res,
                env_path=None,
                model="gpt-4o-mini",
                cache_dir=Path(DEFAULT_STORE_DIR) / CACHE_DIRNAME,
                max_docs=2,
                max_chunks_per_doc=8,
                max_total_context_chars=12000,
            )
            t2 = time.perf_counter()
        except Exception as exc:  # pragma: no cover - CLI convenience
            raise SystemExit(f"Error: {exc}") from exc
        _print_result(res)
        _print_answer(ans, cites)
        print(f"Retrieval latency: {t1 - t0:.3f}s")
        print(f"Generation latency: {t2 - t1:.3f}s")
        print(f"Total latency: {t2 - t0:.3f}s")
        return

    # Advanced mode with explicit subcommand/args
    parser = argparse.ArgumentParser(description="Search the JSONL vector store (exact cosine)")
    sub = parser.add_subparsers(dest="cmd")

    q = sub.add_parser("query", help="Run a similarity search")
    q.add_argument("query", type=str, help="Search query text")
    q.add_argument("env_path", nargs="?", default=None, help="Path to .env file with OPENAI_KEY")
    q.add_argument("store_dir", nargs="?", default=DEFAULT_STORE_DIR, help="Vector store directory")
    q.add_argument("k", nargs="?", type=int, default=8, help="Top-K base hits")
    q.add_argument("neighbor_window", nargs="?", type=int, default=1, help="Neighbor window per base hit")
    q.add_argument("max_context_chars", nargs="?", type=int, default=6000, help="Max merged context chars per doc")
    q.add_argument("--answer", action="store_true", help="Also generate an LLM answer from top contexts")
    q.add_argument("--max-docs", type=int, default=1, help="Max documents to include in answer context")
    q.add_argument("--max-chunks", type=int, default=8, help="Max chunks per doc in answer context")
    q.add_argument("--llm-model", type=str, default="gpt-4o-mini", help="LLM model name for generation")
    q.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "faiss", "hnswlib", "ann", "exact"],
        help="Retrieval backend to use (default: auto).",
    )

    args = parser.parse_args()

    if args.cmd != "query":
        parser.print_help()
        raise SystemExit(1)

    env_path = Path(args.env_path) if args.env_path else None
    store_dir = Path(args.store_dir)

    try:
        t0 = time.perf_counter()
        res = search(
            args.query,
            store_dir=store_dir,
            env_path=env_path,
            k=args.k,
            neighbor_window=args.neighbor_window,
            per_doc_limit=None,
            max_context_chars=args.max_context_chars,
            backend=args.backend,
        )
        t1 = time.perf_counter()
        ans, cites = ("", [])
        t2 = t1
        if args.answer:
            ans, cites = generate_answer(
                args.query,
                res,
                env_path=env_path,
                model=args.llm_model,
                cache_dir=store_dir / CACHE_DIRNAME,
                max_docs=args.max_docs,
                max_chunks_per_doc=args.max_chunks,
                max_total_context_chars=args.max_context_chars,
            )
            t2 = time.perf_counter()
    except Exception as exc:  # pragma: no cover - CLI convenience
        raise SystemExit(f"Error: {exc}") from exc

    _print_result(res)
    if args.answer:
        _print_answer(ans, cites)
        print(f"Retrieval latency: {t1 - t0:.3f}s")
        print(f"Generation latency: {t2 - t1:.3f}s")
        print(f"Total latency: {t2 - t0:.3f}s")
    else:
        print(f"Latency: {t1 - t0:.3f}s")


if __name__ == "__main__":
    main()
