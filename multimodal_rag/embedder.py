from __future__ import annotations

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image


class ClipEmbedder:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "auto",
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
        return embeddings / norms

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)

        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                tokens = self.tokenizer(batch).to(self.device)
                feats = self.model.encode_text(tokens)
                feats = feats.cpu().numpy().astype(np.float32)
                out.append(feats)

        return self._normalize(np.vstack(out))

    def embed_images(
        self, image_paths: list[str], batch_size: int = 32
    ) -> tuple[np.ndarray, list[int]]:
        if not image_paths:
            return np.zeros((0, 512), dtype=np.float32), []

        tensors: list[torch.Tensor] = []
        kept_indexes: list[int] = []
        for idx, img_path in enumerate(image_paths):
            try:
                image = Image.open(Path(img_path)).convert("RGB")
                tensors.append(self.preprocess(image))
                kept_indexes.append(idx)
            except Exception:
                continue

        if not tensors:
            return np.zeros((0, 512), dtype=np.float32), []

        image_batch = torch.stack(tensors)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, image_batch.shape[0], batch_size):
                batch = image_batch[start : start + batch_size].to(self.device)
                feats = self.model.encode_image(batch)
                feats = feats.cpu().numpy().astype(np.float32)
                out.append(feats)

        return self._normalize(np.vstack(out)), kept_indexes
