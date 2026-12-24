"""CLI runner for RetrieveIQ Phase 6 retrieval evaluation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.session import SessionLocal  # noqa: E402
from app.evaluation.qrels import (  # noqa: E402
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_QRELS_PATH,
    QrelsError,
    format_qrels_review_table,
    generate_qrels,
    save_qrels,
)
from app.evaluation.runner import (  # noqa: E402
    DEFAULT_EVAL_TOP_K,
    DEFAULT_METHODS,
    DEFAULT_REPETITIONS,
    DEFAULT_REPORT_PATH,
    EvaluationRunner,
    EvaluationRunnerError,
    save_markdown_report,
)
from app.retrieval.dispatcher import RetrievalMethod  # noqa: E402
from app.retrieval.hybrid import DEFAULT_CANDIDATE_K  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser for retrieval evaluation CLI."""
    parser = argparse.ArgumentParser(
        description="Run RetrieveIQ Phase 6 retrieval benchmark evaluation across retrieval strategies."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional name recorded in PostgreSQL evaluation_runs.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=[m.value for m in RetrievalMethod],
        default=[m.value for m in DEFAULT_METHODS],
        help="Retrieval methods to evaluate (default: all four methods).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_EVAL_TOP_K,
        help=f"Final evaluation cutoff top_k (default: {DEFAULT_EVAL_TOP_K}).",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help=f"Candidate pool size for hybrid/hybrid_rerank (default: {DEFAULT_CANDIDATE_K}).",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_REPETITIONS,
        help=f"Number of steady-state repetitions per question (default: {DEFAULT_REPETITIONS}).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Number of untimed warm-up queries before steady-state timing (default: 1).",
    )
    parser.add_argument(
        "--include-recall-20",
        action="store_true",
        help="Also compute Recall@20 / Hit@20 (raises evaluation top_k to at least 20).",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK_PATH,
        help="Path to benchmark.json.",
    )
    parser.add_argument(
        "--qrels",
        type=Path,
        default=DEFAULT_QRELS_PATH,
        help="Path to audited chunk-level qrels JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output path for generated Markdown report.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip PostgreSQL evaluation_runs persistence and skip overwriting the Markdown report.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip PostgreSQL evaluation_runs persistence while still writing the report.",
    )
    parser.add_argument(
        "--allow-unreviewed-qrels",
        action="store_true",
        help="Allow running even if qrels has reviewed=false.",
    )
    parser.add_argument(
        "--generate-qrels",
        action="store_true",
        help="Generate candidate chunk-level qrels from benchmark.json and PostgreSQL, then exit.",
    )
    return parser


def _print_console_summary(result: dict[str, Any]) -> None:
    print(f"=== RetrieveIQ Phase 6 Evaluation: {result['run_name']} ===")
    print(
        f"Run ID: {result.get('evaluation_run_id') or 'not persisted'} | "
        f"Corpus: {result['corpus']['documents']} docs / {result['corpus']['chunks']} chunks | "
        f"Questions: {result['counts']['answerable']} answerable, {result['counts']['unanswerable']} unanswerable"
    )
    mrr_key = f"mrr_at_{result['config']['mrr_cutoff']}"
    for method_name, entry in result["methods"].items():
        m = entry["metrics"]
        lat = entry["latency"]["all_queries_ms"]
        r5 = f"{m['recall_at_5']:.4f}" if "recall_at_5" in m else "—"
        r10 = f"{m['recall_at_10']:.4f}" if "recall_at_10" in m else "—"
        h5 = f"{m['hit_at_5']:.4f}" if "hit_at_5" in m else "—"
        h10 = f"{m['hit_at_10']:.4f}" if "hit_at_10" in m else "—"
        mrr = f"{m[mrr_key]:.4f}" if mrr_key in m else "—"
        print(
            f"  {method_name:<14} | R@5={r5} R@10={r10} | H@5={h5} H@10={h10} | "
            f"MRR={mrr} | avg={lat['mean_ms']:.2f}ms p50={lat['p50_ms']:.2f}ms p95={lat['p95_ms']:.2f}ms"
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    session_factory: Callable[[], Session] | None = None,
    runner_factory: Callable[..., Any] | None = None,
) -> int:
    """CLI entry point for Phase 6 evaluation."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    resolved_session_factory = session_factory or SessionLocal

    try:
        with resolved_session_factory() as session:
            if args.generate_qrels:
                qrels_data = generate_qrels(session, benchmark_path=args.benchmark)
                save_qrels(qrels_data, args.qrels)
                print(f"Generated candidate qrels at: {args.qrels}")
                print(format_qrels_review_table(qrels_data))
                return 0

            if runner_factory is not None:
                runner = runner_factory(
                    benchmark_path=args.benchmark,
                    qrels_path=args.qrels,
                    require_reviewed_qrels=not args.allow_unreviewed_qrels,
                )
            else:
                runner = EvaluationRunner(
                    benchmark_path=args.benchmark,
                    qrels_path=args.qrels,
                    require_reviewed_qrels=not args.allow_unreviewed_qrels,
                )

            persist_to_db = not (args.dry_run or args.no_db)
            result = runner.run(
                session,
                run_name=args.run_name,
                methods=args.methods,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                include_recall_20=args.include_recall_20,
                repetitions=args.repetitions,
                warmup_runs=args.warmup_runs,
                persist_to_db=persist_to_db,
            )

            _print_console_summary(result)

            if not args.dry_run:
                report_path = save_markdown_report(result, args.output)
                print(f"Markdown report saved to: {report_path}")
            else:
                print("Dry run completed (database write and report write skipped).")
        return 0
    except (EvaluationRunnerError, QrelsError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
