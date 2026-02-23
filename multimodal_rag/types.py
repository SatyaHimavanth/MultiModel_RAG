from dataclasses import dataclass
from typing import Any


@dataclass
class Record:
    record_id: str
    modality: str
    source_path: str
    content: str
    metadata: dict[str, Any]


@dataclass
class RetrievalHit:
    score: float
    record: Record
