import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { EvaluationDetailPage } from "@/pages/EvaluationDetailPage";
import * as evaluationService from "@/services/evaluationService";
import * as healthService from "@/services/healthService";
import type {
  EvaluationDetail,
  EvaluationQuestionsResponse,
  EvaluationSummary,
} from "@/types/evaluation";

beforeAll(() => {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

const PHASE6_SUMMARY: EvaluationSummary = {
  id: "11111111-2222-3333-4444-555555555555",
  run_name: "phase6_baseline",
  status: "completed",
  run_format: "phase6",
  phase: "phase6",
  run_status: "completed",
  schema_version: "1.0",
  evaluated_at: "2026-12-20T12:00:00Z",
  created_at: "2026-12-20T11:55:00Z",
  benchmark_version: "1.0",
  benchmark_sha256: "abc",
  qrels_sha256: "def",
  qrels_reviewed: true,
  corpus: { documents: 9, chunks: 2008 },
  counts: { answerable: 45, unanswerable: 7, relevant_chunk_ids: 71 },
  warmup: null,
  config: { top_k: 10, candidate_k: 20 },
  methods: {
    bm25: {
      method: "bm25",
      metrics: {
        count: 45,
        recall_at_5: 0.71,
        recall_at_10: 0.82,
        hit_at_5: 0.76,
        hit_at_10: 0.87,
        mrr_at_10: 0.64,
        by_question_type: { factual: { recall_at_10: 0.85, mrr_at_10: 0.7 } },
      },
      latency: {
        answerable_ms: { mean_ms: 14.2, p50_ms: 12.1, p95_ms: 25.0 },
      },
      warmup: { warmup_runs: 3, classification: "warm" },
      unanswerable_diagnostics: {
        question_count: 7,
        top1_score_stats: { mean: 11.4, max: 14.8 },
        answerable_top1_score_stats: { mean: 19.2 },
        latency: { mean_ms: 12.5 },
      },
    },
    hybrid_rerank: {
      method: "hybrid_rerank",
      metrics: {
        count: 45,
        recall_at_5: 0.89,
        recall_at_10: 0.94,
        hit_at_5: 0.91,
        hit_at_10: 0.96,
        mrr_at_10: 0.85,
        by_question_type: { factual: { recall_at_10: 0.95, mrr_at_10: 0.88 } },
      },
      latency: {
        answerable_ms: { mean_ms: 185.5, p50_ms: 170.0, p95_ms: 240.0 },
      },
      warmup: null,
      unanswerable_diagnostics: null,
    },
  },
  pipelines: null,
  paired_comparison: null,
  error: null,
  extra_metrics: {},
};

const PHASE7_SUMMARY: EvaluationSummary = {
  id: "e3fc848a-7be7-47c3-a09f-e985631a8386",
  run_name: "phase7_agent_vs_baseline_retry1",
  status: "completed",
  run_format: "phase7",
  phase: "phase7",
  run_status: "completed",
  schema_version: "1.0",
  evaluated_at: "2026-12-23T19:00:00Z",
  created_at: "2026-12-23T18:55:00Z",
  benchmark_version: "1.0",
  benchmark_sha256: "abc",
  qrels_sha256: "def",
  qrels_reviewed: true,
  corpus: { documents: 9, chunks: 2008 },
  counts: { total_questions: 52, answerable: 45, unanswerable: 7 },
  warmup: null,
  config: { top_k: 10, max_retries: 2 },
  methods: null,
  pipelines: {
    no_agent: {
      pipeline: "no_agent",
      total_questions: 52,
      completed_questions: 52,
      error_count: 0,
      errors: [],
      retrieval_final_attempt: {
        recall_at_5: 0.88,
        recall_at_10: 0.93,
        hit_at_5: 0.9,
        hit_at_10: 0.95,
        mrr_at_10: 0.84,
      },
      retrieval_cumulative_pool: null,
      answer_quality: {
        count: 45,
        answered_count: 45,
        mean_token_f1_all: 0.58,
        mean_token_f1_answered_only: 0.58,
        mean_bigram_f1_all: 0.42,
        mean_key_fact_recall_all: 0.72,
        mean_numeric_recall: null,
      },
      citation_quality: {
        valid_citation_rate: 1.0,
        citation_page_precision: 0.91,
        citation_qrels_chunk_precision: 0.79,
        uncited_answer_rate: 0.0,
      },
      abstention_quality: {
        unanswerable_total: 7,
        correct_unanswerable_abstentions: 6,
        unanswerable_abstention_rate: 0.8571,
        answerable_total: 45,
        false_abstentions: 1,
        false_abstention_rate: 0.0222,
        abstention_f1: 0.8571,
        abstention_accuracy: 0.9615,
      },
      agent_retry_diagnostics: null,
      latency: {
        total_ms: { mean_ms: 1450.2, p50_ms: 1320.0, p95_ms: 2100.0 },
      },
      gemini_cost: { total_calls: 52, avg_calls_per_query: 1.0 },
    },
    agent: {
      pipeline: "agent",
      total_questions: 52,
      completed_questions: 52,
      error_count: 0,
      errors: [],
      retrieval_final_attempt: {
        recall_at_5: 0.89,
        recall_at_10: 0.94,
        hit_at_5: 0.92,
        hit_at_10: 0.96,
        mrr_at_10: 0.86,
      },
      retrieval_cumulative_pool: {
        recall_at_5: 0.91,
        recall_at_10: 0.96,
        full_pool_recall: 0.97,
      },
      answer_quality: {
        count: 45,
        answered_count: 44,
        mean_token_f1_all: 0.61,
        mean_token_f1_answered_only: 0.63,
        mean_bigram_f1_all: 0.45,
        mean_key_fact_recall_all: 0.77,
        mean_numeric_recall: 0.8,
      },
      citation_quality: {
        valid_citation_rate: 1.0,
        citation_page_precision: 0.94,
        citation_qrels_chunk_precision: 0.83,
        uncited_answer_rate: 0.0,
      },
      abstention_quality: {
        unanswerable_total: 7,
        correct_unanswerable_abstentions: 7,
        unanswerable_abstention_rate: 1.0,
        answerable_total: 45,
        false_abstentions: 1,
        false_abstention_rate: 0.0222,
        abstention_f1: 0.9333,
        abstention_accuracy: 0.9808,
      },
      agent_retry_diagnostics: {
        answerable_first_pass_sufficiency_rate: 0.84,
        answerable_retry_triggered_rate: 0.16,
        avg_retrieval_attempts_all: 1.35,
      },
      latency: {
        total_ms: { mean_ms: 2890.5, p50_ms: 2450.0, p95_ms: 5100.0 },
      },
      gemini_cost: { total_calls: 120, avg_calls_per_query: 2.31 },
    },
  },
  paired_comparison: {
    has_pipeline_errors: false,
    common_ok_question_count: 52,
    common_answerable_count: 45,
    common_unanswerable_count: 7,
    excluded_question_ids: { union: [] },
    no_agent: {
      retrieval: { recall_at_10: 0.93, mrr_at_10: 0.84 },
      answer_quality: { mean_token_f1_all: 0.58 },
      abstention_quality: { abstention_accuracy: 0.9615 },
    },
    agent: {
      retrieval_final_attempt: { recall_at_10: 0.94, mrr_at_10: 0.86 },
      retrieval_cumulative_pool: { recall_at_10: 0.96, mrr_at_10: 0.87 },
      answer_quality: { mean_token_f1_all: 0.61 },
      abstention_quality: { abstention_accuracy: 0.9808 },
    },
  },
  error: null,
  extra_metrics: {},
};

const PHASE7_QUESTIONS: EvaluationQuestionsResponse = {
  run_id: PHASE7_SUMMARY.id,
  run_name: PHASE7_SUMMARY.run_name,
  status: "completed",
  run_format: "phase7",
  available: true,
  message: null,
  items: [
    {
      question_id: "q_001",
      question_type: "factual",
      is_answerable: true,
      expected_doc_id: "attention_is_all_you_need",
      expected_page: 3,
      question: "What is scaled dot-product attention?",
      pipelines: {
        no_agent: {
          status: "ok",
          abstained: false,
          total_latency_ms: 1120,
          citations: [{ chunk_id: "c1" }],
          answer_quality: { token_f1: 0.75, key_fact_recall: 0.9 },
        },
        agent: {
          status: "ok",
          abstained: false,
          total_latency_ms: 2150,
          citations: [{ chunk_id: "c1" }],
          retrieval: { final_chunk_ids: ["c1", "c2"] },
          agent: {
            retry_count: 1,
            retrieval_attempts: 2,
            evidence_grade: "sufficient",
            grade_reason: "Formula found on page 4.",
            query_history: [
              "What is scaled dot-product attention?",
              "scaled dot-product attention equation softmax",
            ],
          },
          answer_quality: { token_f1: 0.82, key_fact_recall: 1.0 },
        },
      },
      methods: null,
    },
  ],
  total: 52,
  limit: 20,
  offset: 0,
};

function renderDetailRoute(runId: string) {
  return render(
    <MemoryRouter initialEntries={[`/evaluations/${runId}`]}>
      <Routes>
        <Route path="/evaluations/:runId" element={<EvaluationDetailPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("EvaluationDetailPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
  });

  it("renders Phase 6 metrics, question type breakdown, and unavailable per-question message", async () => {
    vi.spyOn(evaluationService, "getEvaluationSummary").mockResolvedValue(
      PHASE6_SUMMARY,
    );
    vi.spyOn(evaluationService, "getEvaluationQuestions").mockResolvedValue({
      run_id: PHASE6_SUMMARY.id,
      run_name: PHASE6_SUMMARY.run_name,
      status: "completed",
      run_format: "phase6",
      available: false,
      message: "Per-question diagnostics are not stored for Phase 6.",
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });

    renderDetailRoute(PHASE6_SUMMARY.id);

    expect(
      await screen.findByText("Phase 6 Retrieval Method Comparison"),
    ).toBeInTheDocument();
    expect(screen.getAllByText("BM25").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Hybrid + Rerank").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("Recall@10 & MRR@10 by Question Type")).toBeInTheDocument();
    expect(
      await screen.findByText(
        "Per-question diagnostics are not stored for Phase 6.",
      ),
    ).toBeInTheDocument();
  });

  it("renders Phase 7 pipelines, paired comparison, expandable per-question row, and raw JSON", async () => {
    const user = userEvent.setup();
    vi.spyOn(evaluationService, "getEvaluationSummary").mockResolvedValue(
      PHASE7_SUMMARY,
    );
    const questionsSpy = vi
      .spyOn(evaluationService, "getEvaluationQuestions")
      .mockResolvedValue(PHASE7_QUESTIONS);
    const rawDetail: EvaluationDetail = {
      id: PHASE7_SUMMARY.id,
      run_name: PHASE7_SUMMARY.run_name,
      status: "completed",
      run_format: "phase7",
      created_at: PHASE7_SUMMARY.created_at,
      config: PHASE7_SUMMARY.config,
      metrics: { raw_flag: true },
    };
    const detailSpy = vi
      .spyOn(evaluationService, "getEvaluationDetail")
      .mockResolvedValue(rawDetail);

    renderDetailRoute(PHASE7_SUMMARY.id);

    expect(await screen.findByText("Phase 7 Pipeline Overview")).toBeInTheDocument();
    expect(screen.getAllByText("No Agent (Single-Pass)").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("Agent (LangGraph)").length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText("Paired Comparison (Common OK Questions)"),
    ).toBeInTheDocument();

    // Expand per-question row and check agent retry / grade reason details
    const toggleButton = await screen.findByLabelText("Toggle details for q_001");
    await user.click(toggleButton);

    expect(await screen.findByText("Formula found on page 4.")).toBeInTheDocument();
    expect(
      screen.getByText("scaled dot-product attention equation softmax"),
    ).toBeInTheDocument();

    // Filter by pipeline
    await user.selectOptions(screen.getByLabelText("Filter by pipeline"), "agent");
    await waitFor(() => {
      expect(questionsSpy).toHaveBeenCalledWith(
        PHASE7_SUMMARY.id,
        expect.objectContaining({ pipeline: "agent", offset: 0 }),
      );
    });

    // Lazy Raw JSON toggle
    await user.click(screen.getByRole("button", { name: /View Raw JSON/i }));
    await waitFor(() => {
      expect(detailSpy).toHaveBeenCalledWith(PHASE7_SUMMARY.id);
    });
    expect(await screen.findByText(/raw_flag/)).toBeInTheDocument();
  });

  it("handles Phase 7 runs without paired_comparison and unknown/failed runs safely", async () => {
    const unknownFailedSummary: EvaluationSummary = {
      id: "99999999-2222-3333-4444-555555555555",
      run_name: "failed_run",
      status: "failed",
      run_format: "unknown",
      phase: null,
      run_status: "failed",
      schema_version: null,
      evaluated_at: null,
      created_at: "2026-12-25T10:00:00Z",
      benchmark_version: null,
      benchmark_sha256: null,
      qrels_sha256: null,
      qrels_reviewed: null,
      corpus: null,
      counts: null,
      warmup: null,
      config: {},
      methods: null,
      pipelines: null,
      paired_comparison: null,
      error: { message: "Database timeout during evaluation" },
      extra_metrics: {},
    };

    vi.spyOn(evaluationService, "getEvaluationSummary").mockResolvedValue(
      unknownFailedSummary,
    );
    vi.spyOn(evaluationService, "getEvaluationQuestions").mockResolvedValue({
      run_id: unknownFailedSummary.id,
      run_name: "failed_run",
      status: "failed",
      run_format: "unknown",
      available: false,
      message: "No per-question results available.",
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });

    renderDetailRoute(unknownFailedSummary.id);

    expect(await screen.findByText("Recorded Run Error")).toBeInTheDocument();
    expect(
      screen.getByText(/Database timeout during evaluation/),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Structured comparison metrics unavailable"),
    ).toBeInTheDocument();
  });

  it("renders error banner when evaluation summary fails to load", async () => {
    vi.spyOn(evaluationService, "getEvaluationSummary").mockRejectedValue(
      new Error("Evaluation run not found"),
    );

    renderDetailRoute("missing-id");

    expect(await screen.findByText("Unable to load evaluation run")).toBeInTheDocument();
    expect(screen.getByText("Evaluation run not found")).toBeInTheDocument();
  });
});
