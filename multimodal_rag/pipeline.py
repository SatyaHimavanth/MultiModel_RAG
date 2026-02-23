from __future__ import annotations

from dataclasses import asdict
import os

from .embedder import ClipEmbedder
from .generator import (
    azure_openai_grounded_answer,
    local_grounded_answer,
    openai_grounded_answer,
)
from .ingest import build_records
from .store import FaissStore


class MultiModalRAG:
    def __init__(self, index_dir: str, device: str = "auto") -> None:
        self.embedder = ClipEmbedder(device=device)
        self.store = FaissStore(index_dir=index_dir)

    def ingest(
        self,
        data_dir: str,
        chunk_size: int = 220,
        chunk_overlap: int = 40,
        batch_size: int = 32,
    ) -> dict:
        text_records, image_records, image_paths = build_records(
            data_dir=data_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        all_embeddings = []
        all_records = []

        if text_records:
            text_embeddings = self.embedder.embed_texts(
                [r.content for r in text_records], batch_size=batch_size
            )
            all_embeddings.append(text_embeddings)
            all_records.extend(text_records)

        if image_records:
            image_embeddings, kept_indexes = self.embedder.embed_images(
                image_paths, batch_size=batch_size
            )
            kept_records = [image_records[i] for i in kept_indexes]
            if len(kept_records) == image_embeddings.shape[0]:
                all_embeddings.append(image_embeddings)
                all_records.extend(kept_records)

        if all_embeddings:
            import numpy as np

            joined = np.vstack(all_embeddings)
            self.store.add(joined, all_records)

        return {
            "text_records": len(text_records),
            "image_records": len(image_records),
            "indexed_records": len(all_records),
        }

    def query(
        self,
        question: str,
        top_k: int = 6,
        generator: str = "azureopenai",
        openai_model: str = "gpt-4o-mini",
        azure_deployment: str = "",
        azure_api_version: str = "2024-10-21",
        azure_endpoint: str = "",
    ) -> dict:
        q_vec = self.embedder.embed_texts([question], batch_size=1)
        hits = self.store.search(q_vec, top_k=top_k)

        if generator == "openai":
            answer = openai_grounded_answer(question, hits, model=openai_model)
        elif generator == "azureopenai":
            deployment = (
                azure_deployment
                or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
                or os.getenv("CHAT_DEPLOYMENT_NAME", "")
            )
            answer = azure_openai_grounded_answer(
                question,
                hits,
                deployment=deployment,
                api_version=azure_api_version,
                endpoint=azure_endpoint or None,
            )
        else:
            answer = local_grounded_answer(question, hits)

        return {
            "answer": answer,
            "hits": [
                {
                    "score": h.score,
                    "record": asdict(h.record),
                }
                for h in hits
            ],
        }
