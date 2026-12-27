export type EvaluationRunFormat = "phase6" | "phase7" | "unknown";

export interface EvaluationCorpusInfo {
  documents?: number | null;
  chunks?: number | null;
  [key: string]: unknown;
}

export interface EvaluationCountsInfo {
  total_questions?: number | null;
  answerable?: number | null;
  unanswerable?: number | null;
  relevant_chunk_ids?: number | null;
  [key: string]: unknown;
}

export interface LatencyStats {
  count?: number;
  mean_ms?: number | null;
  p50_ms?: number | null;
  p95_ms?: number | null;
  min_ms?: number | null;
  max_ms?: number | null;
}

export interface ScoreStats {
  count?: number;
  min?: number | null;
  mean?: number | null;
  p50?: number | null;
  p95?: number | null;
  max?: number | null;
}

export interface EvaluationRunSummary {
  id: string;
  run_name: string;
  status: string;
  run_format: EvaluationRunFormat;
  phase: string | null;
  schema_version: string | null;
  evaluated_at: string | null;
  created_at: string;
  config: Record<string, unknown>;
  methods: string[];
  pipelines: string[];
  counts: EvaluationCountsInfo | null;
  corpus: EvaluationCorpusInfo | null;
  has_paired_comparison: boolean;
  has_per_question: boolean;
}

export interface EvaluationListResponse {
  items: EvaluationRunSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface EvaluationDetail {
  id: string;
  run_name: string;
  status: string;
  run_format: EvaluationRunFormat;
  created_at: string;
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
}

// ---------- Phase 6 summary types ----------

export interface Phase6RetrievalMetrics {
  count?: number;
  recall_at_5?: number | null;
  recall_at_10?: number | null;
  recall_at_20?: number | null;
  hit_at_5?: number | null;
  hit_at_10?: number | null;
  hit_at_20?: number | null;
  mrr_at_10?: number | null;
  by_question_type?: Record<string, Record<string, number | null>>;
  [key: string]: unknown;
}

export interface Phase6MethodLatency {
  answerable_ms?: LatencyStats | null;
  all_queries_ms?: LatencyStats | null;
  [key: string]: unknown;
}

export interface Phase6WarmupInfo {
  warmup_runs?: number;
  first_warmup_ms?: number | null;
  included_cold_start?: boolean | null;
  classification?: string | null;
  [key: string]: unknown;
}

export interface Phase6UnanswerableDiagnostics {
  question_count?: number;
  top1_score_stats?: ScoreStats | null;
  answerable_top1_score_stats?: ScoreStats | null;
  latency?: LatencyStats | null;
  [key: string]: unknown;
}

export interface Phase6MethodSummary {
  method: string;
  metrics: Phase6RetrievalMetrics | null;
  latency: Phase6MethodLatency | null;
  warmup: Phase6WarmupInfo | null;
  unanswerable_diagnostics: Phase6UnanswerableDiagnostics | null;
  [key: string]: unknown;
}

// ---------- Phase 7 summary types ----------

export interface Phase7RetrievalBlock {
  count?: number;
  recall_at_5?: number | null;
  recall_at_10?: number | null;
  hit_at_5?: number | null;
  hit_at_10?: number | null;
  mrr_at_10?: number | null;
  full_pool_recall?: number | null;
  by_question_type?: Record<string, Record<string, number | null>>;
  [key: string]: unknown;
}

export interface Phase7AnswerQuality {
  count?: number;
  answered_count?: number;
  mean_token_f1_all?: number | null;
  mean_bigram_f1_all?: number | null;
  mean_key_fact_recall_all?: number | null;
  mean_numeric_recall?: number | null;
  mean_token_f1_answered_only?: number | null;
  mean_bigram_f1_answered_only?: number | null;
  [key: string]: unknown;
}

export interface Phase7CitationQuality {
  valid_citation_rate?: number | null;
  invalid_or_out_of_range_citation_rate?: number | null;
  citation_provenance_failure_rate?: number | null;
  uncited_answer_rate?: number | null;
  citation_page_precision?: number | null;
  citation_qrels_chunk_precision?: number | null;
  [key: string]: unknown;
}

export interface Phase7AbstentionQuality {
  unanswerable_total?: number;
  correct_unanswerable_abstentions?: number;
  unanswerable_errors?: number;
  unanswerable_abstention_rate?: number | null;
  unanswerable_abstention_coverage?: number | null;
  answerable_total?: number;
  answerable_errors?: number;
  false_abstentions?: number;
  false_abstention_rate?: number | null;
  abstention_precision?: number | null;
  abstention_recall?: number | null;
  abstention_f1?: number | null;
  abstention_accuracy?: number | null;
  benchmark_total_questions?: number;
  [key: string]: unknown;
}

export interface Phase7RetryDiagnostics {
  answerable_first_pass_sufficiency_rate?: number | null;
  answerable_retry_triggered_rate?: number | null;
  answerable_retry_recovery_rate?: number | null;
  avg_retrieval_attempts_all?: number | null;
  avg_retrieval_attempts_answerable?: number | null;
  [key: string]: unknown;
}

export interface Phase7PipelineLatency {
  total_ms?: LatencyStats | null;
  per_stage_ms?: Record<string, LatencyStats> | null;
  [key: string]: unknown;
}

export interface Phase7GeminiCost {
  total_calls?: number | null;
  avg_calls_per_query?: number | null;
  calls_by_stage?: Record<string, number | null> | null;
  [key: string]: unknown;
}

export interface Phase7PipelineSummary {
  pipeline: string;
  total_questions: number | null;
  completed_questions: number | null;
  error_count: number | null;
  errors: Array<Record<string, unknown>>;
  retrieval_final_attempt: Phase7RetrievalBlock | null;
  retrieval_cumulative_pool: Phase7RetrievalBlock | null;
  answer_quality: Phase7AnswerQuality | null;
  citation_quality: Phase7CitationQuality | null;
  abstention_quality: Phase7AbstentionQuality | null;
  agent_retry_diagnostics: Phase7RetryDiagnostics | null;
  latency: Phase7PipelineLatency | null;
  gemini_cost: Phase7GeminiCost | null;
  [key: string]: unknown;
}

export interface Phase7PairedComparison {
  has_pipeline_errors?: boolean;
  common_ok_question_count?: number;
  common_answerable_count?: number;
  common_unanswerable_count?: number;
  common_question_ids?: string[];
  excluded_question_ids?: {
    no_agent?: string[];
    agent?: string[];
    union?: string[];
  };
  no_agent?: {
    retrieval?: Phase7RetrievalBlock | null;
    answer_quality?: Phase7AnswerQuality | null;
    abstention_quality?: Phase7AbstentionQuality | null;
  };
  agent?: {
    retrieval_final_attempt?: Phase7RetrievalBlock | null;
    retrieval_cumulative_pool?: Phase7RetrievalBlock | null;
    answer_quality?: Phase7AnswerQuality | null;
    abstention_quality?: Phase7AbstentionQuality | null;
  };
  [key: string]: unknown;
}

export interface EvaluationSummary {
  id: string;
  run_name: string;
  status: string;
  run_format: EvaluationRunFormat;
  phase: string | null;
  run_status: string | null;
  schema_version: string | null;
  evaluated_at: string | null;
  created_at: string;
  benchmark_version: string | null;
  benchmark_sha256: string | null;
  qrels_sha256: string | null;
  qrels_reviewed: boolean | null;
  corpus: EvaluationCorpusInfo | null;
  counts: EvaluationCountsInfo | null;
  warmup: Record<string, unknown> | null;
  config: Record<string, unknown>;
  methods: Record<string, Phase6MethodSummary> | null;
  pipelines: Record<string, Phase7PipelineSummary> | null;
  paired_comparison: Phase7PairedComparison | null;
  error: Record<string, unknown> | null;
  extra_metrics: Record<string, unknown>;
}

// ---------- Per-question types ----------

export interface Phase6QuestionMethodEntry {
  question_id?: string;
  question_type?: string | null;
  expected_doc_id?: string | null;
  expected_page?: number | null;
  retrieved_count?: number;
  retrieved_chunk_ids?: string[];
  retrieved_doc_ids?: string[];
  retrieved_pages?: number[];
  retrieved_scores?: number[];
  top1_score?: number | null;
  hit_ranks?: number[];
  reciprocal_rank?: number | null;
  recall_at_5?: number | null;
  recall_at_10?: number | null;
  hit_at_5?: number | null;
  hit_at_10?: number | null;
  mean_latency_ms?: number | null;
  [key: string]: unknown;
}

export interface Phase7QuestionPipelineEntry {
  question_id?: string;
  status?: string;
  abstained?: boolean;
  did_generate?: boolean;
  question?: string;
  expected_answer?: string;
  verified_answer?: string;
  answer?: string;
  citations?: Array<Record<string, unknown>>;
  verification?: Record<string, unknown> | null;
  retrieval?: {
    final_chunk_ids?: string[];
    final_doc_ids?: string[];
    final_pages?: number[];
    final_scores?: number[];
    pool_chunk_ids?: string[];
    accepted_chunk_ids?: string[];
    [key: string]: unknown;
  } | null;
  agent?: {
    retry_count?: number;
    retrieval_attempts?: number;
    query_history?: string[];
    evidence_grade?: string | null;
    grade_reason?: string;
    [key: string]: unknown;
  } | null;
  answer_quality?: {
    token_f1?: number | null;
    bigram_f1?: number | null;
    numeric_recall?: number | null;
    key_fact_recall?: number | null;
    [key: string]: unknown;
  } | null;
  total_latency_ms?: number | null;
  gemini_calls?: Record<string, number> | null;
  error?: {
    type?: string;
    message?: string;
    [key: string]: unknown;
  } | null;
  [key: string]: unknown;
}

export interface EvaluationQuestion {
  question_id: string | null;
  question_type: string | null;
  is_answerable: boolean | null;
  expected_doc_id: string | null;
  expected_page: number | null;
  pipelines: Record<string, Phase7QuestionPipelineEntry> | null;
  methods: Record<string, Phase6QuestionMethodEntry> | null;
  question?: string | null;
  expected_answer?: string | null;
  actual_answer?: string | null;
  [key: string]: unknown;
}

export interface EvaluationQuestionsResponse {
  run_id: string;
  run_name: string;
  status: string;
  run_format: EvaluationRunFormat;
  available: boolean;
  message: string | null;
  items: EvaluationQuestion[];
  total: number;
  limit: number;
  offset: number;
}
