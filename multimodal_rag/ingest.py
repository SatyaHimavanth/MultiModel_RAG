from __future__ import annotations

import re
import uuid
from pathlib import Path

from .types import Record

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".json",
    ".csv",
    ".log",
    ".py",
    ".js",
    ".ts",
    ".html",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    words = re.split(r"\s+", text.strip())
    words = [w for w in words if w]
    if not words:
        return []

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def _extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        return ""

    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    except Exception:
        return ""


def _load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _extract_pdf_text(path)
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def build_records(
    data_dir: str,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
) -> tuple[list[Record], list[Record], list[str]]:
    root = Path(data_dir)
    text_records: list[Record] = []
    image_records: list[Record] = []
    image_paths: list[str] = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix in TEXT_EXTENSIONS or suffix == ".pdf":
            text = _load_text(path).strip()
            if not text:
                continue
            chunks = _chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for idx, chunk in enumerate(chunks):
                text_records.append(
                    Record(
                        record_id=str(uuid.uuid4()),
                        modality="text",
                        source_path=str(path),
                        content=chunk,
                        metadata={"chunk_index": idx},
                    )
                )

        if suffix in IMAGE_EXTENSIONS:
            image_paths.append(str(path))
            image_records.append(
                Record(
                    record_id=str(uuid.uuid4()),
                    modality="image",
                    source_path=str(path),
                    content=f"Image file: {path.name}",
                    metadata={},
                )
            )

    return text_records, image_records, image_paths
