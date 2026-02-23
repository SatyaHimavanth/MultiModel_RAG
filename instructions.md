# MultiModel_RAG Debug Instructions

This file explains how to understand and debug this project quickly.

## 1) Project Map

- `multimodal_rag/cli.py`: command-line entrypoint (`ingest`, `query`)
- `multimodal_rag/pipeline.py`: high-level orchestration of ingest/query
- `multimodal_rag/ingest.py`: loads files and chunks text
- `multimodal_rag/embedder.py`: CLIP text/image embeddings
- `multimodal_rag/store.py`: FAISS index persistence and search
- `multimodal_rag/generator.py`: local/OpenAI grounded answer generation
- `multimodal_rag/types.py`: dataclasses (`Record`, `RetrievalHit`)
- `pyproject.toml`: dependencies + script config for `uv`
- `uv.lock`: locked dependency graph

## 2) Fast Start

Run from repo root:

```powershell
uv sync
uv run multimodal-rag --help
```

If this fails, fix environment issues first before debugging code.

## 3) Execution Flow

### Ingest Flow

```text
cli.py (ingest)
-> pipeline.py:MultiModalRAG.ingest
-> ingest.py:build_records
-> embedder.py:embed_texts / embed_images
-> store.py:add (writes index.faiss + records.jsonl)
```

### Query Flow

```text
cli.py (query)
-> pipeline.py:MultiModalRAG.query
-> embedder.py:embed_texts(question)
-> store.py:search
-> generator.py:local_grounded_answer or openai_grounded_answer
```

## 4) Minimal Repro Commands

Use a tiny local dataset to isolate issues:

```powershell
mkdir data -Force
"This is a multimodal rag test document." | Out-File data/test.txt -Encoding utf8
uv run multimodal-rag ingest --data-dir ./data --index-dir ./index
uv run multimodal-rag query --index-dir ./index --question "What is this document about?"
```

If ingest succeeds but query fails, focus on `embedder.py`, `store.py`, and `generator.py`.

## 5) Where Bugs Usually Happen

- Dependency/build issues:
  - `uv sync` errors
  - missing CPU/GPU torch compatibility
- Image/PDF ingestion:
  - unreadable file formats
  - corrupt image files skipped silently
- Embedding/index mismatch:
  - `embeddings and records length mismatch` from `store.py`
- Empty retrieval:
  - no data indexed
  - question embedding generated, but index empty
- OpenAI mode:
  - missing `OPENAI_API_KEY`
  - model name access not available

## 6) Debug Checklist (In Order)

1. Confirm CLI works:
   - `uv run multimodal-rag --help`
2. Confirm data is found:
   - run ingest and check returned JSON counts
3. Confirm index files exist:
   - `index/index.faiss`
   - `index/records.jsonl`
4. Confirm query returns hits:
   - run query and inspect evidence list
5. If no hits:
   - verify `records.jsonl` has lines
   - recreate index from scratch
6. If OpenAI mode fails:
   - `echo $env:OPENAI_API_KEY`
   - retry with `--generator local` to isolate LLM/network issues

## 7) Useful Debug Commands

```powershell
# Rebuild clean index
Remove-Item -Recurse -Force .\index -ErrorAction SilentlyContinue
uv run multimodal-rag ingest --data-dir ./data --index-dir ./index

# Inspect indexed records count
(Get-Content .\index\records.jsonl | Measure-Object -Line).Lines

# Python syntax check
uv run python -m compileall multimodal_rag main.py
```

## 8) Adding Temporary Logs

For hard issues, add short prints in these points:

- `pipeline.py:ingest` after record creation and after embedding
- `store.py:add` before writing vectors
- `store.py:search` print `index.ntotal`, `top_k`, returned ids/scores
- `generator.py` print whether local or OpenAI path is used

Then rerun minimal repro and remove logs after fix.

## 9) Reset Strategy

If behavior looks inconsistent:

1. Delete `index/`
2. Re-run ingest
3. Re-run local query
4. Then test OpenAI query

This separates indexing bugs from generation bugs.
