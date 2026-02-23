# MultiModel_RAG

A practical multimodal RAG implementation inspired by IBM's multimodal RAG pattern:

- ingest both text and images
- embed both modalities into a shared vector space (CLIP)
- retrieve relevant text and images from one FAISS index
- generate grounded answers from retrieved context

## What this implements

- **True multimodal retrieval**: text query can retrieve text chunks and images.
- **Local-first**:
  - local retrieval + local extractive answer mode (no API key)
  - optional OpenAI generator mode for richer answers
- **Filesystem corpus**: recursively indexes files in a folder.

## Supported file types

- Text: `.txt`, `.md`, `.rst`, `.json`, `.csv`, `.log`, `.py`, `.js`, `.ts`, `.html`
- PDF: `.pdf` (text extraction via `pypdf`)
- Images: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`

## Setup

```bash
uv sync
```

## Ingest a corpus

```bash
uv run multimodal-rag ingest --data-dir ./data --index-dir ./index
```

Options:

- `--chunk-size` words per text chunk (default `220`)
- `--chunk-overlap` overlap words (default `40`)
- `--batch-size` embedding batch size (default `32`)
- `--device` (`cpu`, `cuda`, `auto`)

## Query

Local generator (no API key):

```bash
uv run multimodal-rag query --index-dir ./index --question "What does the architecture look like?" --top-k 6
```

OpenAI multimodal generator:

```bash
set OPENAI_API_KEY=your_key
uv run multimodal-rag query --index-dir ./index --question "Summarize the diagrams" --generator openai --openai-model gpt-4o-mini
```

Azure OpenAI multimodal generator:

```bash
set AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com
set AZURE_OPENAI_API_KEY=your_key
set AZURE_OPENAI_DEPLOYMENT=your_deployment_name
uv run multimodal-rag query --index-dir ./index --question "Summarize the diagrams" --generator azureopenai
```

## Quick test with included sample data

```bash
uv run multimodal-rag ingest --data-dir ./data_dir --index-dir ./index
uv run multimodal-rag query --index-dir ./index --question "What are the main components?"
```

## Output

Query command prints:

- final answer
- retrieved evidence list (score, modality, source path)

## Notes

- First run downloads CLIP model weights.
- If you only want retrieval and grounded snippets, use default local generator.
- Re-running ingest appends to existing index; remove `index/` for a clean rebuild.
