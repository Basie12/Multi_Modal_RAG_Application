# -*- coding: utf-8 -*-
"""
evaluation/gate.py

The eval regression gate CI runs on every pull request.

Parses the label PDFs, indexes them in an in-memory Qdrant, runs the golden
set through hybrid retrieval (dense + sparse, RRF; no reranker, so it needs
no 2 GB model and runs in minutes on a CI runner) and compares the retrieval
metrics with a stored baseline. A drop beyond the tolerance fails the build.

That covers what changes most often — parsing, tables, chunking, embedding,
fusion. The reranked and generation evals are slower or paid and run on
demand (`python -m evaluation.runner run`).

    python -m evaluation.gate                    # compare with the baseline
    python -m evaluation.gate --update-baseline  # after an intended change
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("LOG_LEVEL", "WARNING")

from config.settings import PROJECT_ROOT, settings  # noqa: E402

BASELINE = PROJECT_ROOT / "evaluation" / "baseline.json"
METRICS = ("recall_at_5", "recall_at_20", "ndcg_at_5", "mrr", "hit_at_1")
TOLERANCE = 0.02


def measure() -> dict[str, float]:
    """Hybrid retrieval metrics on the golden set, from a fresh in-memory index."""
    from qdrant_client import QdrantClient

    from evaluation.runner import load_golden_set, run_eval
    from src.core.context import single_tenant
    from src.ingestion import build_embedder
    from src.parsing import ComplexPDFParser
    from src.repositories.qdrant_repo import QdrantRepository
    from src.retrieval import NoOpReranker, RetrievalService

    embedder = build_embedder()
    if "stub" in embedder.name:
        sys.exit(f"Embedder is {embedder.name!r}: the model did not load, so metrics would be meaningless.")
    repo = QdrantRepository(client=QdrantClient(":memory:"), collection="gate")
    repo.ensure_collection(dimension=embedder.dimension, with_sparse=embedder.supports_sparse)
    with tempfile.TemporaryDirectory() as scratch:
        for pdf in sorted(settings.data_dir.glob("*.pdf")):
            result = ComplexPDFParser(pdf, output_dir=Path(scratch) / pdf.stem).parse(save_output=False)
            dense, sparse = embedder.embed_chunks(result.chunks)
            repo.upsert_chunks(chunks=result.chunks, dense_vectors=dense, sparse_vectors=sparse,
                               ctx=single_tenant(pdf.stem, f"{pdf.stem}_v1"))
            print(f"  {pdf.stem}: {len(result.chunks)} chunks", flush=True)

    retrieval = RetrievalService(repository=repo, embedder=embedder, reranker=NoOpReranker())
    summary, _ = run_eval(load_golden_set(), "gate_hybrid", retrieval, None)
    return {m: round(getattr(summary, m), 4) for m in METRICS}


def compare(current: dict[str, float], baseline: dict[str, float], tolerance: float) -> list[str]:
    """Metrics that dropped by more than the tolerance."""
    return [
        f"{m}: {current[m]:.3f} < baseline {baseline[m]:.3f} - {tolerance}"
        for m in METRICS
        if m in baseline and current[m] < baseline[m] - tolerance
    ]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Retrieval regression gate.")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    current = measure()
    print(f"hybrid retrieval on the golden set ({time.perf_counter() - started:.0f}s):")
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
    for m in METRICS:
        base = f"   baseline {baseline[m]:.3f}" if m in baseline else ""
        print(f"  {m:13s} {current[m]:.3f}{base}")

    if args.update_baseline:
        args.baseline.write_text(json.dumps(current, indent=2) + "\n")
        print(f"baseline written to {args.baseline}")
        return 0
    if not baseline:
        print(f"no baseline at {args.baseline}; run with --update-baseline")
        return 1
    failures = compare(current, baseline, args.tolerance)
    for f in failures:
        print(f"REGRESSION {f}")
    print("gate:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
