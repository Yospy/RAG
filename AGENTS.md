# Repository Guidelines

## Project Structure & Module Organization
- Root contains the RAG entry points: `vector_ops.py` (indexing pipeline), `retrival.py` (query CLI), and `text_extractor.py` (IO, summarization, OpenAI key loading).
- `vector_store/` is append-only storage (`metadata.json`, `docs.jsonl`, `chunks.jsonl`) plus caches under `cache/`, FAISS HNSW artifacts under `faiss/`, and optional hnswlib ANN files under `ann/`.
- `extractions/` stores raw extraction transcripts for auditability; keep large files out of version control.

## Build, Test, and Development Commands
```bash
python3 vector_ops.py index <path> --env .env --store vector_store --chunk-size 1200 --overlap 200
python3 retrival.py "What does the pipeline do?"
python3 retrival.py query "Explain neighbor expansion" .env vector_store 8 1 6000 --answer --max-docs 1 --backend faiss
```
- First command indexes a file or directory into the local JSONL store and refreshes the ANN/FAISS neighbors.
- Second command runs a fast retrieval-only query using existing embeddings.
- Third command exposes advanced knobs for answer synthesis, context limits, and backend selection via `--backend` (options: auto, faiss, hnswlib, ann, exact).
- Set `OPENAI_KEY` in `.env` before running commands; they fail fast if the key is missing.

## Coding Style & Naming Conventions
- Target Python 3.9+ with four-space indentation and PEP 8 naming (`snake_case` for functions, `CamelCase` for dataclasses).
- Keep functions short, add type hints on public helpers, and prefer descriptive parameter names over abbreviations.
- When writing JSONL, use UTF-8 encoding and deterministic ordering; avoid mutating prior records.
- Side-effectful utilities should stay in CLI `main()` blocks so the modules remain importable for tests.

## Testing Guidelines
- There is no automated suite yet; add focused `pytest` modules alongside new features and seed fixtures from `vector_store/`.
- Name tests `test_<feature>.py` and exercise both indexing (`index_path`) and retrieval flows with small temporary stores.

## Commit & Pull Request Guidelines
- Follow the existing history’s concise imperative style (`Add caching for queries`, `Refine chunk overlap`).
- Group related changes per commit and include context on latency or accuracy impact in the body when relevant.
- PRs should summarize the problem, list reproducible test output, link any tracked issues, and call out schema changes to `vector_store/`.

## Security & Configuration Tips
- Keep `.env` out of version control and never print API keys in logs.
- Treat `vector_store/` as sensitive; rotate or re-index with `--force` if documents change or must be removed.
- Before sharing artifacts, strip `cache/answers.jsonl` to avoid leaking question histories.
