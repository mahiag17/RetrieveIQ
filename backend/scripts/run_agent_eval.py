"""CLI runner for RetrieveIQ Phase 7 Agent vs. No-Agent benchmark evaluation."""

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

from app.agent.state import DEFAULT_MAX_RETRIES  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.evaluation.agent_eval import (  # noqa: E402
    DEFAULT_AGENT_EVAL_CANDIDATE_K,
    DEFAULT_AGENT_EVAL_REPORT_PATH,
    DEFAULT_AGENT_EVAL_RUN_NAME,
    DEFAULT_AGENT_EVAL_TOP_K,
    AgentComparisonEvaluator,
    AgentEvaluationError,
    save_agent_eval_markdown_report,
)
from app.evaluation.qrels import (  # noqa: E402
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_QRELS_PATH,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for Phase 7 Agent vs. No-Agent CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate RetrieveIQ Phase 7 LangGraph agent against single-pass no-agent baseline."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=DEFAULT_AGENT_EVAL_RUN_NAME,
        help=f"Run name recorded in PostgreSQL evaluation_runs (default: {DEFAULT_AGENT_EVAL_RUN_NAME}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_AGENT_EVAL_TOP_K,
        help=f"Final retrieval cutoff top_k for both pipelines (default: {DEFAULT_AGENT_EVAL_TOP_K}).",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_AGENT_EVAL_CANDIDATE_K,
        help=f"Candidate pool size for hybrid_rerank (default: {DEFAULT_AGENT_EVAL_CANDIDATE_K}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Maximum agent rewrite retries (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of benchmark questions to run (useful for smoke tests).",
    )
    parser.add_argument(
        "--question-ids",
        nargs="+",
        default=None,
        help="Optional list of specific question_ids (e.g., q_001 q_026 q_046) to run.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip optional LLM-as-judge calls and run deterministic metrics only.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.25,
        help="Minimum pacing delay between Gemini requests in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=None,
        help="Optional JSON cache file to resume interrupted evaluation runs.",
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
        help="Path to reviewed benchmark_qrels.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_AGENT_EVAL_REPORT_PATH,
        help=f"Path for generated Markdown report (default: {DEFAULT_AGENT_EVAL_REPORT_PATH}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip PostgreSQL persistence and skip writing the Markdown report.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip PostgreSQL evaluation_runs persistence while still writing the Markdown report.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    print(f"=== RetrieveIQ Phase 7 Comparison: {result['run_name']} ===")
    print(
        f"Run ID: {result.get('evaluation_run_id') or 'not persisted'} | "
        f"Status: {result.get('run_status', 'completed')} | "
        f"Questions: {result['counts']['total_questions']} "
        f"(answerable={result['counts']['answerable']}, unanswerable={result['counts']['unanswerable']})"
    )
    for name in ("no_agent", "agent"):
        p = result["pipelines"][name]
        ret = p["retrieval_final_attempt"]
        cit = p["citation_quality"]
        abst = p["abstention_quality"]
        lat = p["latency"]["total_ms"]
        cost = p["gemini_cost"]
        r5 = f"{ret.get('recall_at_5', 0.0):.4f}"
        r10 = f"{ret.get('recall_at_10', 0.0):.4f}"
        mrr = f"{ret.get('mrr_at_10', 0.0):.4f}"
        bench_unans = abst.get("benchmark_unanswerable_total", abst.get("unanswerable_total", 0))
        ok_unans = abst.get("unanswerable_total", 0)
        tp_unans = abst.get("correct_unanswerable_abstentions", 0)
        print(
            f"  {name:<10} | ok={p['completed_questions']}/{p['total_questions']} err={p['error_count']} | "
            f"R@5={r5} R@10={r10} MRR={mrr} | cit_valid={cit['valid_citation_rate']:.4f} | "
            f"unans={tp_unans}/{ok_unans}ok ({tp_unans}/{bench_unans}bench) abst_f1={abst['abstention_f1']:.4f} | "
            f"avg={lat['mean_ms']:.1f}ms | gemini_calls={cost['total_calls']}"
        )
    paired = result.get("paired_comparison")
    if isinstance(paired, dict) and paired.get("has_pipeline_errors"):
        p_na = paired["no_agent"]["retrieval"]
        p_ag = paired["agent"]["retrieval_final_attempt"]
        print(
            f"  paired     | common_ok={paired['common_ok_question_count']} "
            f"(ans={paired['common_answerable_count']}) | "
            f"R@5={p_na.get('recall_at_5', 0.0):.4f} vs {p_ag.get('recall_at_5', 0.0):.4f} | "
            f"R@10={p_na.get('recall_at_10', 0.0):.4f} vs {p_ag.get('recall_at_10', 0.0):.4f}"
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    session_factory: Callable[[], Session] | None = None,
    evaluator_factory: Callable[..., Any] | None = None,
) -> int:
    """CLI entrypoint for Phase 7 Agent vs. No-Agent benchmark evaluation."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    resolved_session_factory = session_factory or SessionLocal

    try:
        with resolved_session_factory() as session:
            if evaluator_factory is not None:
                evaluator = evaluator_factory(
                    benchmark_path=args.benchmark,
                    qrels_path=args.qrels,
                    delay_seconds=args.delay_seconds,
                )
            else:
                evaluator = AgentComparisonEvaluator(
                    benchmark_path=args.benchmark,
                    qrels_path=args.qrels,
                    delay_seconds=args.delay_seconds,
                )

            persist_to_db = not (args.dry_run or args.no_db)
            result = evaluator.run(
                session,
                run_name=args.run_name,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                max_retries=args.max_retries,
                limit=args.limit,
                question_ids=args.question_ids,
                skip_judge=args.skip_judge,
                cache_path=args.cache_file,
                persist_to_db=persist_to_db,
            )

            _print_summary(result)

            if not args.dry_run:
                report_path = save_agent_eval_markdown_report(result, args.output)
                print(f"Markdown report saved to: {report_path}")
            else:
                print("Dry run completed (database write and report write skipped).")
        return 0
    except (AgentEvaluationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
