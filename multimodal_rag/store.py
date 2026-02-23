from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .types import Record, RetrievalHit


class FaissStore:
    def __init__(self, index_dir: str) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "index.faiss"
        self.records_path = self.index_dir / "records.jsonl"

    def _load_index(self) -> faiss.Index | None:
        if not self.index_path.exists():
            return None
        return faiss.read_index(str(self.index_path))

    def _load_records(self) -> list[Record]:
        if not self.records_path.exists():
            return []
        records: list[Record] = []
        with self.records_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                records.append(Record(**data))
        return records

    def add(self, embeddings: np.ndarray, records: list[Record]) -> None:
        if embeddings.shape[0] != len(records):
            raise ValueError("embeddings and records length mismatch")
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            return

        vectors = embeddings.astype(np.float32)
        index = self._load_index()
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(self.index_path))

        with self.records_path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(asdict(rec), ensure_ascii=True) + "\n")

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[RetrievalHit]:
        index = self._load_index()
        records = self._load_records()
        if index is None or not records:
            return []

        top_k = max(1, min(top_k, index.ntotal))
        q = query_vector.astype(np.float32)
        if q.ndim == 1:
            q = q[None, :]
        scores, indices = index.search(q, top_k)

        hits: list[RetrievalHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(records):
                continue
            hits.append(RetrievalHit(score=float(score), record=records[idx]))
        return hits
