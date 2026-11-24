# -*- coding: utf-8 -*-
"""
evaluation/runner.py

Runs the golden set against a configuration and records the results.

Three commands:

    python -m evaluation.runner bootstrap    # draft questions from real chunks
    python -m evaluation.runner run          # evaluate one config
    python -m evaluation.runner compare      # A/B two or more configs

`bootstrap` exists because writing 40 questions by hand is the thing that
stops people building a golden set at all. It drafts candidates from
chunks that are actually in your index, so every expected_source is real
by construction. The drafts still need human review — an unverified
golden set measures nothing.

Every run records (config_id, golden_set_version, commit_sha) so two runs
are comparable by construction rather than by memory.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config.settings import PROJECT_ROOT, settings
from logger.custom_logger import CustomLogger
from evaluation.metrics import (
    EvalSummary,
    ExpectedSource,
    GoldenItem,
    ItemResult,
    compare,
    numeric_exactness,
    score_item,
    summarize,
)

logger = CustomLogger().get_logger(__name__)

EVAL_DIR = PROJECT_ROOT / "evaluation"
GOLDEN_SET = EVAL_DIR / "golden_set.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


# ------------------------------------------------------------
# Golden set I/O
# ------------------------------------------------------------


def load_golden_set(path: Path = GOLDEN_SET) -> list[GoldenItem]:
    if not path.exists():
        raise FileNotFoundError(
            f"No golden set at {path}. Run: python -m evaluation.runner bootstrap"
        )

    items: list[GoldenItem] = []
    for line_no, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            items.append(GoldenItem(**json.loads(line)))
        except Exception as exc:
            logger.warning("golden_item_skipped", line=line_no, error=str(exc))

    if not items:
        raise ValueError(f"{path} contains no valid items")
    return items


def save_golden_set(items: list[GoldenItem], path: Path = GOLDEN_SET) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item.model_dump(), ensure_ascii=False) + "\n")


def golden_set_version(path: Path = GOLDEN_SET) -> str:
    """Content hash, so a changed golden set is a different version."""
    import hashlib

    if not path.exists():
        return "none"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def commit_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


# ------------------------------------------------------------
# Bootstrap
# ------------------------------------------------------------

CLAUSE_HEADING = re.compile(r"§\s*([\d.]+)")

QUESTION_TEMPLATES = {
    "text": [
        "What does section {section} say?",
        "What are the obligations under section {section}?",
    ],
    "table_summary": [
        "What values are listed in the table on page {page}?",
        "Summarize the table on page {page}.",
    ],
    "image": [
        "What does the figure on page {page} show?",
    ],
}

UNANSWERABLE_SEEDS = [
    "What is the governing law of the state of Wyoming under this agreement?",
    "What is the CEO's home address?",
    "How many employees does the counterparty have in Singapore?",
    "What is the annual revenue projection for 2035?",
    "Which arbitration panel in Reykjavik handles disputes?",
]


def bootstrap(chunks_path: Path, n: int = 30, seed: int = 0) -> list[GoldenItem]:
    """Draft golden-set candidates from real parsed chunks.

    Every drafted item points at a page that genuinely exists, so the
    expected_source is correct even when the question needs rewriting.
    Roughly 15% are unanswerable controls.
    """
    data = json.loads(chunks_path.read_text("utf-8"))
    rng = random.Random(seed)

    usable = [c for c in data if len(c.get("text", "")) > 150]
    if not usable:
        raise ValueError(f"No substantial chunks found in {chunks_path}")

    n_answerable = max(1, int(n * 0.85))
    sampled = rng.sample(usable, min(n_answerable, len(usable)))

    items: list[GoldenItem] = []
    for i, chunk in enumerate(sampled, start=1):
        content_type = chunk.get("content_type", "text")
        page = chunk.get("page_number", 0)
        section = chunk.get("section_ref")

        templates = QUESTION_TEMPLATES.get(content_type, QUESTION_TEMPLATES["text"])
        question = rng.choice(templates).format(
            section=section or "?", page=page
        )

        excerpt = " ".join(chunk.get("text", "").split())[:300]

        items.append(
            GoldenItem(
                id=f"eval_{i:03d}",
                question=question,
                expected_source=ExpectedSource(
                    page_no=page,
                    chunk_ids=[str(chunk.get("chunk_no", ""))],
                ),
                expected_answer="",  # fill in by hand
                content_type=(
                    "table" if content_type.startswith("table") else content_type
                ),
                notes=f"DRAFT — rewrite the question. Source excerpt: {excerpt}",
            )
        )

    for j, question in enumerate(UNANSWERABLE_SEEDS[: max(1, n - len(items))], start=1):
        items.append(
            GoldenItem(
                id=f"eval_neg_{j:03d}",
                question=question,
                unanswerable=True,
                notes="Control: the system should abstain.",
            )
        )

    return items


# ------------------------------------------------------------
# Run
# ------------------------------------------------------------


def build_services(
    collection: Optional[str] = None,
    qdrant_path: Optional[str] = None,
    enable_rerank: bool = True,
    top_k: int = 6,
    offline: bool = False,
):
    """Construct retrieval and generation for one configuration."""
    from qdrant_client import QdrantClient

    from src.generation import GenerationService
    from src.repositories.qdrant_repo import QdrantRepository
    from src.retrieval import RetrievalService

    client = (
        QdrantClient(path=qdrant_path)
        if qdrant_path
        else QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    )
    repository = QdrantRepository(
        client=client, collection=collection or settings.qdrant_collection
    )
    retrieval = RetrievalService(
        repository=repository, enable_rerank=enable_rerank, offline=offline
    )
    generation = GenerationService(retrieval=retrieval, offline=offline)
    return retrieval, generation


def run_eval(
    items: list[GoldenItem],
    config_id: str,
    retrieval,
    generation=None,
    top_k: int = 6,
    strict: bool = False,
    skip_generation: bool = False,
    golden_path: Path = GOLDEN_SET,
) -> tuple[EvalSummary, list[ItemResult]]:
    """Evaluate every item under one configuration."""
    from src.core.context import system_context

    ctx = system_context()
    results: list[ItemResult] = []

    for i, item in enumerate(items, start=1):
        try:
            retrieved = retrieval.search(item.question, ctx, top_k=max(top_k, 20))
            hits = [
                {
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "page_no": c.page_no,
                    "content_type": c.content_type,
                }
                for c in retrieved.chunks
            ]

            result = score_item(item, hits, strict=strict)
            result.retrieval_ms = retrieved.latency_ms
            result.abstained = retrieved.abstained

            # Generation is optional: retrieval-only runs are fast and
            # free, which matters when sweeping a threshold.
            if generation is not None and not skip_generation:
                answer = generation.answer(item.question, ctx, top_k=top_k)
                result.abstained = answer.abstained
                result.answer = answer.text
                result.generation_ms = answer.generation_ms
                if not answer.abstained:      # a refusal is scored as a missed answer instead
                    result.numeric_exactness, result.missing_numbers = numeric_exactness(
                        item.expected_numbers, answer.text
                    )
                if answer.citation_report:
                    result.citation_coverage = answer.citation_report.coverage
                    result.has_invalid_citation = bool(
                        answer.citation_report.hallucinated_markers
                    )

            results.append(result)

        except Exception as exc:
            logger.warning("eval_item_failed", item_id=item.id, error=str(exc))
            results.append(
                ItemResult(
                    item_id=item.id,
                    question=item.question,
                    unanswerable=item.unanswerable,
                    error=str(exc),
                )
            )

        if i % 10 == 0:
            logger.info("eval_progress", done=i, total=len(items))

    return summarize(results, config_id, golden_set_version(golden_path)), results


def save_results(
    summary: EvalSummary, results: list[ItemResult], config: dict[str, Any]
) -> Path:
    """Persist one run. Comparability comes from recording the config."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"{summary.config_id}_{stamp}.json"

    path.write_text(
        json.dumps(
            {
                "config_id": summary.config_id,
                "config": config,
                "golden_set_version": summary.golden_set_version,
                "commit_sha": commit_sha(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "summary": summary.model_dump(),
                "items": [r.model_dump() for r in results],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return path


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------


def cmd_bootstrap(args) -> None:
    chunks_path = Path(args.chunks or settings.output_dir / "chunks.json")
    if not chunks_path.exists():
        raise SystemExit(
            f"No chunks at {chunks_path}. Parse a document first:\n"
            f"  python -c \"from src.parsing import ComplexPDFParser; "
            f"ComplexPDFParser('data/your.pdf').parse()\""
        )

    items = bootstrap(chunks_path, n=args.n, seed=args.seed)

    if GOLDEN_SET.exists() and not args.force:
        raise SystemExit(f"{GOLDEN_SET} exists. Use --force to overwrite.")

    save_golden_set(items, GOLDEN_SET)

    print(f"Drafted {len(items)} items -> {GOLDEN_SET}")
    print(f"  {sum(1 for i in items if not i.unanswerable)} answerable")
    print(f"  {sum(1 for i in items if i.unanswerable)} unanswerable controls")
    print()
    print("These are DRAFTS. Before trusting any number from them:")
    print("  1. Rewrite each question the way a user would actually ask it.")
    print("  2. Fill in expected_answer.")
    print("  3. Verify expected_source points at the right page.")
    print("  4. Delete any item you cannot answer yourself from the document.")


def cmd_run(args) -> None:
    items = load_golden_set(Path(args.golden))
    retrieval, generation = build_services(
        collection=args.collection,
        qdrant_path=args.qdrant_path,
        enable_rerank=not args.no_rerank,
        offline=args.offline,
    )

    started = time.perf_counter()
    summary, results = run_eval(
        items,
        config_id=args.config_id,
        retrieval=retrieval,
        generation=None if args.retrieval_only else generation,
        top_k=args.top_k,
        strict=args.strict,
        golden_path=Path(args.golden),
    )
    elapsed = time.perf_counter() - started

    path = save_results(
        summary,
        results,
        {
            "embedding_model": settings.embedding_model,
            "reranker": None if args.no_rerank else settings.reranker_model,
            "generation_model": settings.generation_model,
            "top_k": args.top_k,
            "abstain_threshold": settings.abstain_threshold,
            "rerank_top_n": settings.rerank_top_n,
            "chunk_size": settings.chunk_size_tokens,
        },
    )

    print()
    print(summary.table())
    if summary.by_content_type:
        print("\n  nDCG@5 by content type:")
        for content_type, value in sorted(summary.by_content_type.items()):
            print(f"    {content_type:16} {value:.3f}")
    print(f"\n  {elapsed:.0f}s · saved to {path.relative_to(PROJECT_ROOT)}")


def cmd_compare(args) -> None:
    summaries = []
    for path in args.results:
        data = json.loads(Path(path).read_text("utf-8"))
        summaries.append(EvalSummary(**data["summary"]))

    versions = {s.golden_set_version for s in summaries}
    if len(versions) > 1:
        print("WARNING: runs used different golden sets. Not comparable.\n")

    print(compare(summaries))


def cmd_calibrate(args) -> None:
    """Measure top rerank scores on the golden set and suggest ABSTAIN_THRESHOLD."""
    from evaluation.calibration import report, score_rows
    from src.core.context import system_context

    retrieval, _ = build_services(
        collection=args.collection, qdrant_path=args.qdrant_path,
        enable_rerank=True, offline=args.offline,
    )
    if getattr(retrieval.reranker, "name", "none") == "none":
        sys.exit("No reranker loaded (install sentence-transformers): abstention "
                 "only runs on reranked results, so there is nothing to calibrate.")

    items = load_golden_set(Path(args.golden))
    started = time.perf_counter()
    rows = score_rows(retrieval, items, system_context(), top_k=args.top_k)
    result = report(rows, current=settings.abstain_threshold)
    result.update(reranker=settings.reranker_model, embedding_model=settings.embedding_model,
                  golden_set_version=golden_set_version(Path(args.golden)), top_k=args.top_k)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = RESULTS_DIR / f"calibration_{stamp}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{result['n']} questions ({result['unanswerable']} unanswerable) · "
          f"AUC {result['auc']:.3f} (1.0 = separable, 0.5 = noise)\n")
    print("  threshold | unanswerable caught | answerable refused (evidence was in context)")
    for p in result["sweep"]:
        mark = "  <- current" if p["threshold"] == result["current_threshold"] else (
            "  <- suggested" if p["threshold"] == result["suggested_threshold"] else "")
        print(f"  {p['threshold']:9.4f} | {p['unanswerable_caught']:2d}/{result['unanswerable']:<16d} | "
              f"{p['answerable_refused']:2d} ({p['refused_with_evidence']}){mark}")
    print(f"\n  suggested ABSTAIN_THRESHOLD={result['suggested_threshold']}  "
          f"(highest value that refuses no answerable question whose evidence was retrieved)")
    print(f"  {time.perf_counter() - started:.0f}s · saved to {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden-set evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bootstrap", help="Draft a golden set from parsed chunks.")
    p.add_argument("--chunks", help="Path to chunks.json")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("run", help="Evaluate one configuration.")
    p.add_argument("--config-id", required=True)
    p.add_argument("--collection")
    p.add_argument("--qdrant-path", help="Local Qdrant path, e.g. ./data/qdrant")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--retrieval-only", action="store_true", help="Skip the LLM call.")
    p.add_argument("--strict", action="store_true", help="Match on chunk IDs.")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--golden", default=str(GOLDEN_SET),
                   help="Golden set file, e.g. evaluation/golden_set_labels.jsonl")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("calibrate", help="Suggest ABSTAIN_THRESHOLD from rerank scores.")
    p.add_argument("--collection")
    p.add_argument("--qdrant-path", help="Local Qdrant path, e.g. ./data/qdrant")
    p.add_argument("--top-k", type=int, default=6, help="Chunks passed to the model.")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--golden", default=str(GOLDEN_SET), help="Golden set file.")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("compare", help="Compare saved runs.")
    p.add_argument("results", nargs="+")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
