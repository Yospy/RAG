"""Index-only RAG utilities: chunk, embed, and store to JSON.

This module focuses on storing vectors (no retrieval yet), keeping things
simple, robust, and human-inspectable. It reuses existing extraction and
summarization helpers from ``text_extractor.py`` and leverages LlamaIndex for
embeddings to reduce code surface and improve reliability.

What it does
------------
- Extract raw text from a file or directory.
- Summarize the full document for quick context.
- Chunk the text deterministically (character-based with overlap).
- Embed each chunk using OpenAI embeddings via LlamaIndex.
- Persist to local JSONL files under ``vector_store/``.

Storage layout (append-only)
----------------------------
- vector_store/metadata.json
  { schema_version, embedding_model, dims, created_at }
- vector_store/docs.jsonl
  { doc_id, source_path, source_mtime, created_at, summary, embedding_model, chunk_count, content_hash }
- vector_store/chunks.jsonl
  { chunk_id, doc_id, chunk_index, chunk_start, chunk_end, text, embedding, embedding_model }

Notes
-----
- "Simple hashing" is used for IDs (SHA-256) and in-memory dicts are expected
  for O(1) lookup later during retrieval (not implemented here). Similarity
  search will be exact cosine scan in a future step.
- We use character-based chunking to keep deterministic spans (start/end).
  This makes storage simpler and traceable.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

# Local extraction + summarization helpers
from text_extractor import (
    extract_text_from_path,
    load_openai_key,
    summarize_text,
)


# ----------------------------
# Constants and configuration
# ----------------------------

SCHEMA_VERSION = "v1"

DEFAULT_STORE_DIR = "vector_store"
DOCS_FILENAME = "docs.jsonl"
CHUNKS_FILENAME = "chunks.jsonl"
METADATA_FILENAME = "metadata.json"

# OpenAI embeddings via LlamaIndex
DEFAULT_EMBED_MODEL = "text-embedding-3-small"
DEFAULT_EMBED_DIMS = 1536  # Known output dims for the default model

# Chunking defaults (character-based)
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


# ----------------------------
# Errors
# ----------------------------


class MetadataMismatchError(RuntimeError):
    """Raised when an existing vector store metadata conflicts with config."""


class MissingDependencyError(ImportError):
    """Raised when a required third-party dependency is unavailable."""


# ----------------------------
# Small utilities
# ----------------------------


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _ensure_store_dir(base: Path) -> None:
    base.mkdir(parents=True, exist_ok=True)


def _store_paths(base: Path) -> tuple[Path, Path, Path]:
    return base / METADATA_FILENAME, base / DOCS_FILENAME, base / CHUNKS_FILENAME


def _read_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return []
    # generator to avoid loading all at once if large
    def _iter():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
    return _iter()


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False))
        f.write("\n")


# ----------------------------
# Metadata IO
# ----------------------------


@dataclass
class StoreMetadata:
    schema_version: str
    embedding_model: str
    dims: int
    created_at: str

    @classmethod
    def new(cls, *, model: str, dims: int) -> "StoreMetadata":
        return cls(
            schema_version=SCHEMA_VERSION,
            embedding_model=model,
            dims=dims,
            created_at=_utc_now_iso(),
        )


def _load_metadata(path: Path) -> Optional[StoreMetadata]:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return StoreMetadata(
        schema_version=data.get("schema_version", ""),
        embedding_model=data.get("embedding_model", ""),
        dims=int(data.get("dims", 0)),
        created_at=data.get("created_at", ""),
    )


def _save_metadata(path: Path, meta: StoreMetadata) -> None:
    payload = {
        "schema_version": meta.schema_version,
        "embedding_model": meta.embedding_model,
        "dims": meta.dims,
        "created_at": meta.created_at,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _init_or_validate_metadata(base_dir: Path, *, model: str, dims: int) -> StoreMetadata:
    meta_path, _, _ = _store_paths(base_dir)
    meta = _load_metadata(meta_path)
    if meta is None:
        meta = StoreMetadata.new(model=model, dims=dims)
        _save_metadata(meta_path, meta)
        return meta
    # Validate
    if meta.schema_version != SCHEMA_VERSION:
        raise MetadataMismatchError(
            f"Vector store schema mismatch: found {meta.schema_version}, expected {SCHEMA_VERSION}"
        )
    if meta.embedding_model != model or meta.dims != dims:
        raise MetadataMismatchError(
            "Vector store embedding config mismatch: "
            f"found model={meta.embedding_model}, dims={meta.dims}; "
            f"expected model={model}, dims={dims}"
        )
    return meta


# ----------------------------
# Chunking
# ----------------------------


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Deterministically split text into overlapping character chunks.

    Returns a list of dicts with: { index, start, end, text }.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    n = len(text)
    chunks: list[dict] = []
    i = 0
    index = 0
    while i < n:
        end = min(n, i + chunk_size)
        piece = text[i:end]
        chunks.append({
            "index": index,
            "start": i,
            "end": end,
            "text": piece,
        })
        index += 1
        if end == n:
            break
        i = end - overlap
        if i <= 0:
            # safety valve; ensure forward progress
            i = end
    return chunks


# ----------------------------
# Embeddings via LlamaIndex
# ----------------------------


def _lazy_openai_embedder(model: str):
    """Return LlamaIndex OpenAI embedding class instance or raise a clear error."""
    try:
        from llama_index.embeddings.openai import OpenAIEmbedding  # type: ignore
    except ImportError as exc:  # pragma: no cover - only hit when dependency missing
        raise MissingDependencyError(
            "llama-index is required for embeddings. Install it via 'pip install llama-index'."
        ) from exc

    return OpenAIEmbedding(model=model)


def embed_texts(texts: list[str], *, model: str = DEFAULT_EMBED_MODEL) -> list[list[float]]:
    """Embed a list of texts using OpenAI embeddings via LlamaIndex."""
    if not texts:
        return []
    embedder = _lazy_openai_embedder(model)
    # Batch embedding for efficiency
    vectors = embedder.get_text_embedding_batch(texts)
    # Expect [[float]]
    return vectors


# ----------------------------
# ID helpers
# ----------------------------


def _compute_doc_id(*, source_path: Path, source_mtime: float, model: str) -> str:
    key = f"{str(source_path)}|{source_mtime}|{SCHEMA_VERSION}|{model}"
    return _sha256_hex(key)


def _compute_chunk_id(doc_id: str, chunk_index: int) -> str:
    return _sha256_hex(f"{doc_id}|{chunk_index}")


# ----------------------------
# Indexing (storing only)
# ----------------------------


def index_path(
    path: Path | str,
    *,
    env_path: Optional[Path] = None,
    store_dir: Path | str = DEFAULT_STORE_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    embed_model: str = DEFAULT_EMBED_MODEL,
    embed_dims: int = DEFAULT_EMBED_DIMS,
    force: bool = False,
    # Optional shortcuts to avoid recomputation when caller already has them
    raw_text: Optional[str] = None,
    precomputed_summary: Optional[str] = None,
) -> dict:
    """Run extract → summarize → chunk → embed → store flow.

    Returns a summary of what was stored: { doc_id, chunk_count, store_dir }.
    """

    base_dir = Path(store_dir)
    _ensure_store_dir(base_dir)
    _init_or_validate_metadata(base_dir, model=embed_model, dims=embed_dims)

    # Ensure OpenAI key is loaded for both summarization and embeddings.
    load_openai_key(env_path)

    # Extract and summarize (reuse if provided)
    target = Path(path).expanduser().resolve()
    if raw_text is None:
        raw_text = extract_text_from_path(target, env_path=env_path)
    if precomputed_summary is None:
        summary = summarize_text(raw_text, env_path=env_path)
    else:
        summary = precomputed_summary

    # Determine a stable doc_id based on path and mtime
    try:
        mtime = target.stat().st_mtime
    except FileNotFoundError:
        # Should not happen since extract_text_from_path already validated
        mtime = 0.0

    doc_id = _compute_doc_id(source_path=target, source_mtime=mtime, model=embed_model)

    meta_path, docs_path, chunks_path = _store_paths(base_dir)

    # Deduplicate if doc_id exists
    exists = False
    for rec in _read_jsonl(docs_path):
        if rec.get("doc_id") == doc_id:
            exists = True
            break
    if exists and not force:
        return {
            "doc_id": doc_id,
            "chunk_count": rec.get("chunk_count", 0),
            "store_dir": str(base_dir),
            "skipped": True,
            "reason": "already indexed",
        }

    # Chunk
    chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
    chunk_texts = [c["text"] for c in chunks]

    # Embed
    vectors = embed_texts(chunk_texts, model=embed_model)
    if any(v is None for v in vectors) or not vectors:
        raise RuntimeError("Embedding failed or returned empty vectors")
    if len(vectors) != len(chunks):
        raise RuntimeError("Mismatch between number of chunks and embeddings")

    # Persist doc record
    doc_record = {
        "doc_id": doc_id,
        "source_path": str(target),
        "source_mtime": mtime,
        "created_at": _utc_now_iso(),
        "summary": summary,
        "embedding_model": embed_model,
        "chunk_count": len(chunks),
        "content_hash": _sha256_hex(raw_text),
    }
    _append_jsonl(docs_path, doc_record)

    # Persist chunks
    for c, vec in zip(chunks, vectors):
        chunk_index = int(c["index"])  # ensure JSON-friendly
        chunk_record = {
            "chunk_id": _compute_chunk_id(doc_id, chunk_index),
            "doc_id": doc_id,
            "chunk_index": chunk_index,
            "chunk_start": int(c["start"]),
            "chunk_end": int(c["end"]),
            "text": c["text"],
            "embedding": vec,
            "embedding_model": embed_model,
        }
        _append_jsonl(chunks_path, chunk_record)

    return {
        "doc_id": doc_id,
        "chunk_count": len(chunks),
        "store_dir": str(base_dir),
        "skipped": False,
    }


# ----------------------------
# Minimal CLI (index only)
# ----------------------------


def _print_usage() -> None:
    print(
        "Usage: python vector_ops.py index <path> [--env .env] [--store vector_store] [--chunk-size 600] [--overlap 120] [--force]",
        "\n  - Indexes the given file or directory and stores vectors under the store_dir (default: vector_store).",
        sep="",
    )


def main() -> None:
    import sys
    import argparse

    if len(sys.argv) < 2 or sys.argv[1] != "index":
        _print_usage()
        raise SystemExit(1)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("cmd", nargs="?")
    parser.add_argument("path", help="File or directory to index")
    parser.add_argument("--env", dest="env_path", default=None, help="Path to .env with OPENAI_KEY")
    parser.add_argument("--store", dest="store_dir", default=DEFAULT_STORE_DIR, help="Vector store directory")
    parser.add_argument("--chunk-size", dest="chunk_size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size (chars)")
    parser.add_argument("--overlap", dest="overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="Chunk overlap (chars)")
    parser.add_argument("--force", action="store_true", help="Re-index even if document already exists")
    args = parser.parse_args(sys.argv[1:])

    env_path = Path(args.env_path) if args.env_path else None
    store_dir = Path(args.store_dir)

    try:
        result = index_path(
            args.path,
            env_path=env_path,
            store_dir=store_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            force=args.force,
        )
    except Exception as exc:  # pragma: no cover - convenience for direct runs
        raise SystemExit(f"Error during indexing: {exc}") from exc

    if result.get("skipped"):
        print(
            f"Skipped indexing (already exists): doc_id={result['doc_id']}, "
            f"chunks={result.get('chunk_count', 0)}. Store: {result['store_dir']}"
        )
    else:
        print(
            f"Indexed successfully: doc_id={result['doc_id']}, chunks={result['chunk_count']}. "
            f"Store: {result['store_dir']}"
        )


if __name__ == "__main__":
    main()
