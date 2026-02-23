from __future__ import annotations

import base64
import os
from pathlib import Path

from openai import AzureOpenAI, OpenAI

from .types import RetrievalHit


def _to_data_url(path: str) -> str:
    ext = Path(path).suffix.lower().replace(".", "") or "png"
    raw = Path(path).read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/{ext};base64,{encoded}"


def _build_context(hits: list[RetrievalHit], max_chars: int = 6000) -> str:
    lines: list[str] = []
    total = 0
    for idx, hit in enumerate(hits, start=1):
        block = (
            f"[{idx}] modality={hit.record.modality} score={hit.score:.4f} "
            f"source={hit.record.source_path}\n{hit.record.content}\n"
        )
        if total + len(block) > max_chars:
            break
        lines.append(block)
        total += len(block)
    return "\n".join(lines)


def local_grounded_answer(question: str, hits: list[RetrievalHit]) -> str:
    if not hits:
        return "No indexed context was retrieved for this question."

    snippets = [h.record.content for h in hits if h.record.modality == "text"][:5]
    images = [h.record.source_path for h in hits if h.record.modality == "image"][:3]

    evidence = " ".join(snippets).strip()
    if not evidence:
        evidence = "No text snippets were retrieved."

    image_note = ""
    if images:
        image_note = " Related images: " + ", ".join(images)

    return f"Question: {question}\nGrounded evidence: {evidence}{image_note}"


def openai_grounded_answer(
    question: str,
    hits: list[RetrievalHit],
    model: str = "gpt-4o-mini",
) -> str:
    client = OpenAI()
    context = _build_context(hits)

    content: list[dict] = [
        {
            "type": "text",
            "text": (
                "Answer the question using only retrieved context. "
                "If evidence is insufficient, say so.\n\n"
                f"Question: {question}\n\nContext:\n{context}"
            ),
        }
    ]

    image_hits = [h for h in hits if h.record.modality == "image"][:2]
    for hit in image_hits:
        try:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _to_data_url(hit.record.source_path)},
                }
            )
        except Exception:
            continue

    resp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": "You are a strict, grounded multimodal RAG assistant.",
            },
            {"role": "user", "content": content},
        ],
    )
    msg = resp.choices[0].message.content
    if isinstance(msg, str):
        return msg
    return str(msg)


def azure_openai_grounded_answer(
    question: str,
    hits: list[RetrievalHit],
    deployment: str,
    api_version: str | None = None,
    endpoint: str | None = None,
    api_key: str | None = None,
) -> str:
    endpoint = endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY")
    api_version = (
        api_version
        or os.getenv("AZURE_OPENAI_API_VERSION")
        or os.getenv("OPENAI_API_VERSION")
        or "2024-10-21"
    )

    if not endpoint:
        raise ValueError("Missing Azure OpenAI endpoint. Set AZURE_OPENAI_ENDPOINT.")
    if not api_key:
        raise ValueError("Missing Azure OpenAI API key. Set AZURE_OPENAI_API_KEY.")
    if not deployment:
        raise ValueError(
            "Missing Azure deployment name. Pass --azure-deployment or set AZURE_OPENAI_DEPLOYMENT or CHAT_DEPLOYMENT_NAME."
        )

    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )
    context = _build_context(hits)

    content: list[dict] = [
        {
            "type": "text",
            "text": (
                "Answer the question using only retrieved context. "
                "If evidence is insufficient, say so.\n\n"
                f"Question: {question}\n\nContext:\n{context}"
            ),
        }
    ]

    image_hits = [h for h in hits if h.record.modality == "image"][:2]
    for hit in image_hits:
        try:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _to_data_url(hit.record.source_path)},
                }
            )
        except Exception:
            continue

    resp = client.chat.completions.create(
        model=deployment,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": "You are a strict, grounded multimodal RAG assistant.",
            },
            {"role": "user", "content": content},
        ],
    )
    msg = resp.choices[0].message.content
    if isinstance(msg, str):
        return msg
    return str(msg)
