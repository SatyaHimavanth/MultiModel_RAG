from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from .pipeline import MultiModalRAG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index text and images from a directory")
    ingest.add_argument("--data-dir", required=True)
    ingest.add_argument("--index-dir", default="./index")
    ingest.add_argument("--chunk-size", type=int, default=220)
    ingest.add_argument("--chunk-overlap", type=int, default=40)
    ingest.add_argument("--batch-size", type=int, default=32)
    ingest.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    query = sub.add_parser("query", help="Query the indexed corpus")
    query.add_argument("--index-dir", default="./index")
    query.add_argument("--question", required=True)
    query.add_argument("--top-k", type=int, default=6)
    query.add_argument(
        "--generator", default="azureopenai", choices=["local", "openai", "azureopenai"]
    )
    query.add_argument("--openai-model", default="gpt-4o-mini")
    query.add_argument(
        "--azure-deployment",
        default="",
        help="Azure deployment (or AZURE_OPENAI_DEPLOYMENT / CHAT_DEPLOYMENT_NAME).",
    )
    query.add_argument(
        "--azure-api-version",
        default="2024-10-21",
        help="Azure OpenAI API version.",
    )
    query.add_argument(
        "--azure-endpoint",
        default="",
        help="Azure endpoint URL (or AZURE_OPENAI_ENDPOINT).",
    )
    query.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])

    return parser


def main() -> None:
    # Load env vars from common locations:
    # 1) repo root .env
    # 2) package-local multimodal_rag/.env
    load_dotenv()
    package_env = Path(__file__).with_name(".env")
    if package_env.exists():
        load_dotenv(dotenv_path=package_env)

    parser = build_parser()
    args = parser.parse_args()

    rag = MultiModalRAG(index_dir=args.index_dir, device=args.device)

    if args.command == "ingest":
        stats = rag.ingest(
            data_dir=args.data_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
        )
        print(json.dumps(stats, indent=2))
        return

    if args.command == "query":
        result = rag.query(
            question=args.question,
            top_k=args.top_k,
            generator=args.generator,
            openai_model=args.openai_model,
            azure_deployment=args.azure_deployment,
            azure_api_version=args.azure_api_version,
            azure_endpoint=args.azure_endpoint,
        )
        print(result["answer"])
        print("\nEvidence:")
        for i, hit in enumerate(result["hits"], start=1):
            record = hit["record"]
            print(
                f"{i}. score={hit['score']:.4f} modality={record['modality']} "
                f"source={record['source_path']}"
            )
        return

    raise RuntimeError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
