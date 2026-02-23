from __future__ import annotations

import argparse

from multimodal_rag.pipeline import MultiModalRAG
from dotenv import load_dotenv
load_dotenv()

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions against an existing FAISS index."
    )
    parser.add_argument("--index-dir", default="./index", help="Path to FAISS index dir.")
    parser.add_argument("--question", default="", help="Single question to ask.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of retrieval hits.")
    parser.add_argument(
        "--generator",
        default="local",
        choices=["local", "openai", "azureopenai"],
        help="Answer generator backend.",
    )
    parser.add_argument("--openai-model", default="gpt-4o-mini")
    parser.add_argument("--azure-deployment", default="")
    parser.add_argument("--azure-api-version", default="2024-10-21")
    parser.add_argument("--azure-endpoint", default="")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive prompt to ask multiple questions.",
    )
    return parser


def ask_once(rag: MultiModalRAG, args: argparse.Namespace, question: str) -> None:
    result = rag.query(
        question=question,
        top_k=args.top_k,
        generator=args.generator,
        openai_model=args.openai_model,
        azure_deployment=args.azure_deployment,
        azure_api_version=args.azure_api_version,
        azure_endpoint=args.azure_endpoint,
    )
    print("\nAnswer:\n")
    print(result["answer"])
    print("\nEvidence:")
    for i, hit in enumerate(result["hits"], start=1):
        record = hit["record"]
        print(
            f"{i}. score={hit['score']:.4f} modality={record['modality']} "
            f"source={record['source_path']}"
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    rag = MultiModalRAG(index_dir=args.index_dir, device=args.device)

    if args.interactive:
        print("Interactive mode. Type 'exit' or 'quit' to stop.")
        while True:
            question = input("\nQuestion> ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break
            ask_once(rag, args, question)
        return

    if not args.question.strip():
        parser.error("Provide --question or use --interactive.")
    ask_once(rag, args, args.question.strip())


if __name__ == "__main__":
    main()
