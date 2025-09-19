"""Utilities for extracting plain text from files or directories using LlamaIndex.

The module expects an ``OPENAI_KEY`` entry inside a ``.env`` file that sits
at the project root. The key is applied to ``OPENAI_KEY`` and ``OPENAI_API_KEY``
environment variables so LlamaIndex and downstream integrations can pick it up.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

SUMMARY_MODEL = 'gpt-4o-mini'
SUMMARY_SYSTEM_PROMPT = (
    'You are an expert technical summarizer. Produce a concise summary with short bullet '
    'points capturing roles, responsibilities, accomplishments, and notable skills. '
    'Preserve important proper nouns and numbers. Do not invent details.'
)

ENV_FILENAME = ".env"
ENV_KEY_NAME = "OPENAI_KEY"
COMPAT_OPENAI_ENV_KEY = "OPENAI_API_KEY"


class MissingOpenAIKeyError(RuntimeError):
    """Raised when the OPENAI key cannot be discovered."""


PLAIN_TEXT_EXTENSIONS = {
    '.txt',
    '.md',
    '.rst',
    '.py',
    '.json',
    '.csv',
    '.tsv',
    '.log',
    '.ini',
    '.cfg',
    '.conf',
    '.yaml',
    '.yml',
}


class MissingDependencyError(ImportError):
    """Raised when a required third-party dependency is unavailable."""


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse a simple .env file into a dictionary.

    Only ``KEY=VALUE`` pairs are considered. Lines that start with ``#`` or are
    blank are ignored. Quotes are stripped if present.
    """

    entries: dict[str, str] = {}
    if not env_path.exists():
        return entries

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        entries[key] = value
    return entries


def load_openai_key(env_path: Optional[Path] = None) -> str:
    """Load the OpenAI API key from the .env file and prime environment vars."""

    path = Path(env_path or ENV_FILENAME)
    env_entries = _parse_env_file(path)
    api_key = env_entries.get(ENV_KEY_NAME) or os.getenv(ENV_KEY_NAME)

    if not api_key:
        raise MissingOpenAIKeyError(
            f"Could not find {ENV_KEY_NAME} in {path} or process environment"
        )

    os.environ[ENV_KEY_NAME] = api_key
    # LlamaIndex expects OPENAI_API_KEY by default, so mirror it for convenience.
    os.environ.setdefault(COMPAT_OPENAI_ENV_KEY, api_key)
    return api_key


def _lazy_simple_directory_reader():
    """Return ``SimpleDirectoryReader`` from LlamaIndex, or raise a clear error."""

    try:
        from llama_index.core import SimpleDirectoryReader  # type: ignore
    except ImportError as exc:  # pragma: no cover - only hit when dependency missing
        raise MissingDependencyError(
            "llama-index is required. Install it via 'pip install llama-index'."
        ) from exc

    return SimpleDirectoryReader


def _lazy_summary_components():
    """Return the OpenAI LLM and chat message classes from LlamaIndex."""

    try:
        from llama_index.core.llms import ChatMessage, MessageRole  # type: ignore
        from llama_index.llms.openai import OpenAI  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise MissingDependencyError(
            "llama-index is required for summarization. Install it via 'pip install llama-index'."
        ) from exc

    return OpenAI, ChatMessage, MessageRole


def _document_text(document: object) -> str:
    """Return the textual payload from a LlamaIndex document instance."""

    if hasattr(document, "get_content"):
        return document.get_content()  # type: ignore[no-any-return]
    if hasattr(document, "text"):
        return document.text  # type: ignore[attr-defined]
    return str(document)


def _iter_files(target: Path, *, recursive: bool, required_exts: Optional[Sequence[str]]) -> list[Path]:
    """Collect and sort files under ``target`` honoring recursion and filters."""

    if target.is_file():
        candidates = [target]
    else:
        if recursive:
            candidates = [p for p in target.rglob('*') if p.is_file()]
        else:
            candidates = [p for p in target.iterdir() if p.is_file()]

    if required_exts:
        allowed = {ext.lower() for ext in required_exts}
        candidates = [p for p in candidates if p.suffix.lower() in allowed]

    return sorted(candidates)



def _is_plain_text_file(path: Path) -> bool:
    """Return True if ``path`` looks like a UTF-8-ish plain text file."""

    suffix = path.suffix.lower()
    if suffix in PLAIN_TEXT_EXTENSIONS:
        return True
    try:
        path.read_text(encoding='utf-8')
        return True
    except UnicodeDecodeError:
        return False



def _read_plain_text(path: Path) -> str:
    """Read a file as UTF-8 text, falling back to permissive decoding."""

    try:
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        return path.read_text(encoding='utf-8', errors='ignore')


def _normalize_whitespace(text: str) -> str:
    """Collapse noisy whitespace while preserving paragraph breaks."""

    text = text.replace('\r\n', '\n')
    paragraphs = re.split(r'\n\s*\n', text)
    normalized: list[str] = []
    for paragraph in paragraphs:
        stripped = paragraph.strip()
        if not stripped:
            continue
        tokens = re.split(r'\s+', stripped)
        normalized.append(' '.join(tokens))
    return '\n\n'.join(normalized)


def summarize_text(
    text: str,
    *,
    env_path: Optional[Path] = None,
    system_prompt: str = SUMMARY_SYSTEM_PROMPT,
    model: str = SUMMARY_MODEL,
) -> str:
    """Generate a concise summary for ``text`` using the configured LLM."""

    cleaned = text.strip()
    if not cleaned:
        return ''

    load_openai_key(env_path)
    OpenAI, ChatMessage, MessageRole = _lazy_summary_components()

    llm = OpenAI(model=model, temperature=0)
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=system_prompt),
        ChatMessage(role=MessageRole.USER, content=cleaned),
    ]
    response = llm.chat(messages)

    message = getattr(response, 'message', None)
    content = getattr(message, 'content', None) if message is not None else None
    if not content:
        content = getattr(response, 'text', None)
    if not content:
        raise RuntimeError('Summarization returned an empty response')

    return content.strip()


def _write_output_file(text: str, *, output_dir: Optional[Path] = None) -> Path:
    """Persist the provided text (e.g. summary) to a timestamped file."""

    base_dir = Path(output_dir) if output_dir is not None else Path.cwd() / 'extractions'
    base_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    candidate = base_dir / f'extraction_{timestamp}.txt'
    counter = 1
    while candidate.exists():
        candidate = base_dir / f'extraction_{timestamp}_{counter}.txt'
        counter += 1

    candidate.write_text(text, encoding='utf-8')
    return candidate


def extract_text_from_path(
    path: Path | str,
    *,
    required_exts: Optional[Sequence[str]] = None,
    recursive: bool = True,
    env_path: Optional[Path] = None,
    normalize_output: bool = True,
) -> str:
    """Extract text from ``path`` using LlamaIndex and return a single string.

    Parameters
    ----------
    path:
        File or directory whose contents will be read.
    required_exts:
        Optional iterable of file extensions (``.pdf``, ``.txt`` ...) to keep.
    recursive:
        Whether to walk sub-directories when ``path`` points to a directory.
    env_path:
        Optional path to the ``.env`` file that stores ``OPENAI_KEY``.
    normalize_output:
        When True, collapse excessive whitespace for easier reading.
    """

    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    files = _iter_files(target, recursive=recursive, required_exts=required_exts)

    if files and all(_is_plain_text_file(file) for file in files):
        raw_text = "\n\n".join(_read_plain_text(file) for file in files)
    else:
        load_openai_key(env_path)

        SimpleDirectoryReader = _lazy_simple_directory_reader()

        exts: Optional[Iterable[str]] = None
        if required_exts is not None:
            exts = tuple(required_exts)

        if target.is_dir():
            reader = SimpleDirectoryReader(
                input_dir=str(target),
                recursive=recursive,
                required_exts=exts,
            )
        else:
            reader = SimpleDirectoryReader(input_files=[str(target)], required_exts=exts)

        documents = reader.load_data()
        raw_text = "\n\n".join(_document_text(doc) for doc in documents)

    if normalize_output:
        return _normalize_whitespace(raw_text)
    return raw_text


__all__ = [
    "MissingDependencyError",
    "MissingOpenAIKeyError",
    "extract_text_from_path",
    "load_openai_key",
    "summarize_text",
]


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        raise SystemExit('Usage: python text_extractor.py <path> [env path] [store dir]')

    target_path = sys.argv[1]
    env_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    store_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    try:
        raw_output = extract_text_from_path(target_path, env_path=env_path)
    except Exception as exc:  # pragma: no cover - convenience for direct runs
        raise SystemExit(f'Error during extraction: {exc}') from exc

    try:
        summary = summarize_text(raw_output, env_path=env_path)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f'Error during summarization: {exc}') from exc

    output_path = _write_output_file(summary)
    print(summary)
    print(f"\nSaved summary to {output_path}")

    # Also index vectors (chunks + embeddings) for this path using vector_ops.
    try:
        from vector_ops import (
            index_path as _index_path,  # lazy import to avoid circulars
            DEFAULT_STORE_DIR as _DEFAULT_STORE_DIR,
        )

        index_kwargs = {
            "path": target_path,
            "env_path": env_path,
            "raw_text": raw_output,
            "precomputed_summary": summary,
        }
        if store_dir is not None:
            index_kwargs["store_dir"] = store_dir

        result = _index_path(**index_kwargs)
        if result.get("skipped"):
            print(
                f"Vectors already indexed: doc_id={result['doc_id']}, chunks={result.get('chunk_count', 0)}. "
                f"Store: {result['store_dir']}"
            )
        else:
            print(
                f"Indexed vectors: doc_id={result['doc_id']}, chunks={result['chunk_count']}. "
                f"Store: {result['store_dir']}"
            )

        # Build or refresh the ANN index so retrieval is ready without extra commands.
        try:
            from retrival import (
                build_ann_index as _build_ann_index,
                build_faiss_index as _build_faiss_index,
            )

            ann_store = Path(result.get("store_dir") or _DEFAULT_STORE_DIR)

            try:
                ann_info = _build_ann_index(ann_store)
                status = ann_info.get("status")
                if status == "built":
                    print(
                        f"ANN index ready: size={ann_info['chunk_count']} path={ann_info['path']}"
                    )
                else:
                    print(f"ANN build: {ann_info}")
            except Exception as ann_exc:
                print(f"ANN index build skipped: {ann_exc}")

            try:
                faiss_info = _build_faiss_index(ann_store)
                status = faiss_info.get("status")
                if status == "built":
                    print(
                        f"FAISS index ready: size={faiss_info['chunk_count']} path={faiss_info['path']}"
                    )
                else:
                    print(f"FAISS build: {faiss_info}")
            except Exception as faiss_exc:
                print(f"FAISS index build skipped: {faiss_exc}")
        except Exception as ann_exc:
            print(f"Vector index refresh skipped: {ann_exc}")
    except Exception as _exc:  # pragma: no cover - keep extraction usable if indexing fails
        print(f"Vector indexing error (non-fatal): {_exc}")
