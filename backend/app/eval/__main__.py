"""python -m app.eval -- run a golden set against a real documents_repository."""
import argparse
import asyncio
import json
import sys
import uuid
from typing import Any, Dict, List

from app.eval.harness import (
    GoldenSetError,
    format_report,
    llm_judge,
    load_golden_set,
    run_evaluation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", required=True, help="Path to the golden-set JSON file.")
    parser.add_argument("--documents_repository-id", required=True, type=uuid.UUID,
                        help="The documents_repository whose documents the questions are about.")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--answers", action="store_true",
                        help="Generate answers and score them too (uses model tokens).")
    parser.add_argument("--no-hybrid", action="store_true", help="Vector search only.")
    parser.add_argument("--output", help="Write the full JSON report here.")
    parser.add_argument("--min-hit-rate", type=float, default=None)
    return parser


async def main(argv: List[str]) -> int:
    args = build_parser().parse_args(argv)
    try:
        golden = load_golden_set(args.golden)
    except (GoldenSetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from app.core.config import settings
    from app.db.session import SessionLocal
    from app.models import DocumentsRepository
    from app.services.llm import LLMService
    from app.services.retrieval import RetrievalService

    top_k = args.top_k or golden.top_k or settings.RETRIEVAL_TOP_K
    hybrid = False if args.no_hybrid else settings.RETRIEVAL_HYBRID

    async with SessionLocal() as db:
        documents_repository = await db.get(DocumentsRepository, args.documents_repository_id)
        if documents_repository is None:
            print(f"error: no documents_repository {args.documents_repository_id}", file=sys.stderr)
            return 2

        async def search(question: str, k: int) -> List[Dict[str, Any]]:
            return await RetrievalService.search(
                db=db, query=question, org_id=documents_repository.org_id,
                documents_repository_id=documents_repository.id, top_k=k, hybrid=hybrid,
            )

        async def answer(question: str, chunks: List[Dict[str, Any]]) -> str:
            result = await LLMService.generate_answer(question=question, chunks=chunks, history=[])
            return result["answer"]

        report = await run_evaluation(
            golden,
            search,
            top_k=top_k,
            answer_fn=answer if args.answers else None,
            judge_fn=llm_judge if args.answers else None,
            settings_snapshot={
                "hybrid": hybrid,
                "reranker": settings.RERANKER,
                "min_score": settings.RETRIEVAL_MIN_SCORE,
                "embedding_provider": settings.EMBEDDING_PROVIDER,
                "llm_model": (
                    settings.DEEPSEEK_MODEL if settings.LLM_PROVIDER == "deepseek"
                    else settings.GROQ_MODEL
                ) if settings.LLM_PROVIDER != "mock" else "mock",
            },
        )

    print(format_report(report))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report.to_dict(), handle, indent=2, default=str)
        print(f"\nFull report written to {args.output}")

    if args.min_hit_rate is not None and report.hit_rate < args.min_hit_rate:
        print(f"\nHit rate {report.hit_rate:.3f} is below the required {args.min_hit_rate:.3f}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main(sys.argv[1:])))
