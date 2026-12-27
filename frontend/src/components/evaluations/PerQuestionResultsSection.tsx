import { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, Info } from "lucide-react";
import {
  Badge,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  Pagination,
} from "@/components/ui";
import {
  formatLatencyValue,
  formatMetricValue,
} from "@/lib/evaluationFormat";
import { getEvaluationQuestions } from "@/services/evaluationService";
import type {
  EvaluationQuestion,
  EvaluationQuestionsResponse,
  EvaluationRunFormat,
} from "@/types/evaluation";

export interface PerQuestionResultsSectionProps {
  runId: string;
  runFormat: EvaluationRunFormat;
  methods: string[];
  pipelines: string[];
}

const PAGE_LIMIT = 20;

export function PerQuestionResultsSection({
  runId,
  runFormat,
  methods,
  pipelines,
}: PerQuestionResultsSectionProps) {
  const [offset, setOffset] = useState(0);
  const [answerableFilter, setAnswerableFilter] = useState<"" | "true" | "false">("");
  const [pipelineFilter, setPipelineFilter] = useState("");
  const [methodFilter, setMethodFilter] = useState("");
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  const [data, setData] = useState<EvaluationQuestionsResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const isAnswerable =
      answerableFilter === "true"
        ? true
        : answerableFilter === "false"
          ? false
          : undefined;

    getEvaluationQuestions(runId, {
      limit: PAGE_LIMIT,
      offset,
      pipeline: pipelineFilter || undefined,
      method: methodFilter || undefined,
      is_answerable: isAnswerable,
      signal: controller.signal,
    })
      .then((response) => {
        if (!controller.signal.aborted) {
          setData(response);
          setErrorMessage(null);
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          const message =
            error instanceof Error
              ? error.message
              : "Failed to load per-question results.";
          setErrorMessage(message);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [runId, offset, answerableFilter, pipelineFilter, methodFilter, refreshTick]);

  const handleAnswerableChange = (nextValue: "" | "true" | "false") => {
    setIsLoading(true);
    setExpandedKey(null);
    setOffset(0);
    setAnswerableFilter(nextValue);
  };

  const handlePipelineChange = (nextValue: string) => {
    setIsLoading(true);
    setExpandedKey(null);
    setOffset(0);
    setPipelineFilter(nextValue);
  };

  const handleMethodChange = (nextValue: string) => {
    setIsLoading(true);
    setExpandedKey(null);
    setOffset(0);
    setMethodFilter(nextValue);
  };

  const handlePageChange = (nextOffset: number) => {
    setIsLoading(true);
    setExpandedKey(null);
    setOffset(nextOffset);
  };

  const handleRetry = () => {
    setIsLoading(true);
    setErrorMessage(null);
    setRefreshTick((prev) => prev + 1);
  };

  const filterControls = (
    <div className="flex flex-wrap items-center gap-2">
      <label className="sr-only" htmlFor="eval-answerable-filter">
        Filter by answerability
      </label>
      <select
        id="eval-answerable-filter"
        aria-label="Filter by answerability"
        value={answerableFilter}
        onChange={(event) =>
          handleAnswerableChange(event.target.value as "" | "true" | "false")
        }
        className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
      >
        <option value="">All Questions</option>
        <option value="true">Answerable Only</option>
        <option value="false">Unanswerable Only</option>
      </select>

      {runFormat === "phase7" && pipelines.length > 0 && (
        <>
          <label className="sr-only" htmlFor="eval-pipeline-filter">
            Filter by pipeline
          </label>
          <select
            id="eval-pipeline-filter"
            aria-label="Filter by pipeline"
            value={pipelineFilter}
            onChange={(event) => handlePipelineChange(event.target.value)}
            className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="">All Pipelines</option>
            {pipelines.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </>
      )}

      {runFormat === "phase6" && methods.length > 0 && (
        <>
          <label className="sr-only" htmlFor="eval-method-filter">
            Filter by method
          </label>
          <select
            id="eval-method-filter"
            aria-label="Filter by method"
            value={methodFilter}
            onChange={(event) => handleMethodChange(event.target.value)}
            className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="">All Methods</option>
            {methods.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </>
      )}
    </div>
  );

  return (
    <Card
      title="Per-Question Results"
      description="Inspect individual benchmark questions, retrieved evidence, and pipeline diagnostics."
      action={filterControls}
      noPadding
    >
      {errorMessage ? (
        <div className="p-5">
          <ErrorBanner
            title="Unable to load per-question results"
            message={errorMessage}
            onRetry={handleRetry}
          />
        </div>
      ) : isLoading && !data ? (
        <div className="p-5">
          <LoadingState mode="skeleton" rows={5} label="Loading per-question results…" />
        </div>
      ) : data && !data.available ? (
        <div className="p-5">
          <EmptyState
            icon={<Info className="h-5 w-5" />}
            title="Per-question diagnostics unavailable"
            description={
              data.message ??
              "This evaluation run does not store per-question records in its metrics payload."
            }
          />
        </div>
      ) : !data || data.items.length === 0 ? (
        <div className="p-5">
          <EmptyState
            title="No matching questions"
            description="No benchmark questions matched the selected filters."
          />
        </div>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="w-8 px-3 py-3" />
                  <th className="px-4 py-3">Question ID</th>
                  <th className="px-4 py-3">Type</th>
                  <th className="px-4 py-3">Answerable</th>
                  <th className="px-4 py-3">Expected Source</th>
                  <th className="px-4 py-3">Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {data.items.map((item, idx) => {
                  const rowKey = item.question_id ?? `row-${offset + idx}`;
                  const isExpanded = expandedKey === rowKey;
                  return (
                    <QuestionRow
                      key={rowKey}
                      item={item}
                      runFormat={runFormat}
                      isExpanded={isExpanded}
                      onToggle={() =>
                        setExpandedKey((prev) => (prev === rowKey ? null : rowKey))
                      }
                    />
                  );
                })}
              </tbody>
            </table>
          </div>
          <Pagination
            total={data.total}
            limit={data.limit}
            offset={data.offset}
            onPageChange={handlePageChange}
            disabled={isLoading}
          />
        </>
      )}
    </Card>
  );
}

interface QuestionRowProps {
  item: EvaluationQuestion;
  runFormat: EvaluationRunFormat;
  isExpanded: boolean;
  onToggle: () => void;
}

function QuestionRow({
  item,
  runFormat,
  isExpanded,
  onToggle,
}: QuestionRowProps) {
  const methodEntries = item.methods ? Object.entries(item.methods) : [];
  const pipelineEntries = item.pipelines ? Object.entries(item.pipelines) : [];

  return (
    <>
      <tr className="hover:bg-slate-50/70">
        <td className="px-3 py-3">
          <button
            type="button"
            onClick={onToggle}
            aria-expanded={isExpanded}
            aria-label={`Toggle details for ${item.question_id ?? "question"}`}
            className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
          >
            {isExpanded ? (
              <ChevronDown className="h-4 w-4" />
            ) : (
              <ChevronRight className="h-4 w-4" />
            )}
          </button>
        </td>
        <td className="px-4 py-3 font-mono font-medium text-slate-900">
          {item.question_id ?? "—"}
        </td>
        <td className="px-4 py-3 capitalize text-slate-700">
          {item.question_type ?? "—"}
        </td>
        <td className="px-4 py-3">
          {item.is_answerable === true ? (
            <Badge tone="completed">Answerable</Badge>
          ) : item.is_answerable === false ? (
            <Badge tone="neutral">Unanswerable</Badge>
          ) : (
            <span className="text-slate-400">—</span>
          )}
        </td>
        <td className="px-4 py-3 text-slate-700">
          {item.expected_doc_id ? (
            <span>
              {item.expected_doc_id}
              {item.expected_page ? ` (p. ${item.expected_page})` : ""}
            </span>
          ) : (
            "—"
          )}
        </td>
        <td className="px-4 py-3 text-slate-700">
          {runFormat === "phase6" && methodEntries.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {methodEntries.map(([mName, mData]) => (
                <span
                  key={mName}
                  className="inline-flex items-center rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700"
                >
                  {mName}: R@10 {formatMetricValue(mData.recall_at_10, 2)} · MRR{" "}
                  {formatMetricValue(mData.reciprocal_rank, 2)}
                </span>
              ))}
            </div>
          ) : pipelineEntries.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {pipelineEntries.map(([pName, pData]) => (
                <span
                  key={pName}
                  className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700"
                >
                  <span className="font-medium">{pName}:</span>
                  <span>{pData.status ?? "unknown"}</span>
                  {pData.abstained && <span>(abstained)</span>}
                  {pData.agent?.retry_count !== undefined && (
                    <span>· retries {pData.agent.retry_count}</span>
                  )}
                </span>
              ))}
            </div>
          ) : (
            <span className="text-slate-400">Expand for details</span>
          )}
        </td>
      </tr>

      {isExpanded && (
        <tr className="bg-slate-50/60">
          <td colSpan={6} className="px-6 py-4">
            <div className="space-y-4">
              {(item.question || item.expected_answer || item.actual_answer) && (
                <div className="grid gap-3 rounded-md border border-slate-200 bg-white p-3.5 text-xs">
                  {item.question && (
                    <div>
                      <span className="font-semibold text-slate-700">Question: </span>
                      <span className="text-slate-900">{item.question}</span>
                    </div>
                  )}
                  {item.expected_answer && (
                    <div>
                      <span className="font-semibold text-slate-700">
                        Expected Answer:{" "}
                      </span>
                      <span className="text-slate-800">{item.expected_answer}</span>
                    </div>
                  )}
                  {item.actual_answer && (
                    <div>
                      <span className="font-semibold text-slate-700">
                        Actual Answer:{" "}
                      </span>
                      <span className="text-slate-800">{item.actual_answer}</span>
                    </div>
                  )}
                </div>
              )}

              {methodEntries.length > 0 && (
                <div className="grid gap-3 md:grid-cols-2">
                  {methodEntries.map(([mName, mData]) => (
                    <div
                      key={mName}
                      className="rounded-md border border-slate-200 bg-white p-3.5"
                    >
                      <div className="flex items-center justify-between gap-2 border-b border-slate-100 pb-2">
                        <span className="font-semibold text-slate-900">{mName}</span>
                        <span className="text-[11px] tabular-nums text-slate-500">
                          Latency: {formatLatencyValue(mData.mean_latency_ms)}
                        </span>
                      </div>
                      <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5 text-[11px]">
                        <div>
                          <dt className="text-slate-500">Recall@5 / Recall@10</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {formatMetricValue(mData.recall_at_5, 2)} /{" "}
                            {formatMetricValue(mData.recall_at_10, 2)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-slate-500">Reciprocal Rank</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {formatMetricValue(mData.reciprocal_rank)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-slate-500">Top-1 Score</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {formatMetricValue(mData.top1_score)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-slate-500">Retrieved Pages</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {mData.retrieved_pages?.slice(0, 5).join(", ") || "—"}
                          </dd>
                        </div>
                      </dl>
                    </div>
                  ))}
                </div>
              )}

              {pipelineEntries.length > 0 && (
                <div className="grid gap-3 md:grid-cols-2">
                  {pipelineEntries.map(([pName, pData]) => (
                    <div
                      key={pName}
                      className="space-y-2.5 rounded-md border border-slate-200 bg-white p-3.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
                        <span className="font-semibold text-slate-900">{pName}</span>
                        <div className="flex items-center gap-2">
                          <Badge
                            tone={
                              pData.status === "ok" || pData.status === "completed"
                                ? "completed"
                                : pData.status === "error" || pData.status === "failed"
                                  ? "failed"
                                  : "neutral"
                            }
                          >
                            {pData.status ?? "unknown"}
                          </Badge>
                          {pData.abstained && <Badge tone="info">Abstained</Badge>}
                        </div>
                      </div>

                      <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-[11px]">
                        <div>
                          <dt className="text-slate-500">Latency</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {formatLatencyValue(pData.total_latency_ms)}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-slate-500">Citations</dt>
                          <dd className="font-medium tabular-nums text-slate-900">
                            {pData.citations ? pData.citations.length : 0}
                          </dd>
                        </div>
                        {pData.answer_quality && (
                          <>
                            <div>
                              <dt className="text-slate-500">Token F1</dt>
                              <dd className="font-medium tabular-nums text-slate-900">
                                {formatMetricValue(pData.answer_quality.token_f1)}
                              </dd>
                            </div>
                            <div>
                              <dt className="text-slate-500">Key Fact Recall</dt>
                              <dd className="font-medium tabular-nums text-slate-900">
                                {formatMetricValue(pData.answer_quality.key_fact_recall)}
                              </dd>
                            </div>
                          </>
                        )}
                      </dl>

                      {pData.retrieval?.final_chunk_ids && (
                        <div className="text-[11px]">
                          <span className="font-medium text-slate-600">
                            Final Chunks ({pData.retrieval.final_chunk_ids.length}):{" "}
                          </span>
                          <span className="font-mono text-slate-700">
                            {pData.retrieval.final_chunk_ids.slice(0, 3).join(", ")}
                            {pData.retrieval.final_chunk_ids.length > 3 ? "…" : ""}
                          </span>
                        </div>
                      )}

                      {pData.agent && (
                        <div className="rounded bg-slate-50 p-2.5 text-[11px] text-slate-700">
                          <div>
                            <span className="font-semibold">Evidence Grade:</span>{" "}
                            {pData.agent.evidence_grade ?? "—"} ·{" "}
                            <span className="font-semibold">Attempts:</span>{" "}
                            {pData.agent.retrieval_attempts ?? "—"} ·{" "}
                            <span className="font-semibold">Retries:</span>{" "}
                            {pData.agent.retry_count ?? 0}
                          </div>
                          {pData.agent.grade_reason && (
                            <p className="mt-1 text-slate-600">
                              {pData.agent.grade_reason}
                            </p>
                          )}
                          {pData.agent.query_history &&
                            pData.agent.query_history.length > 0 && (
                              <div className="mt-1.5">
                                <span className="font-semibold">Query History:</span>
                                <ol className="mt-0.5 list-inside list-decimal space-y-0.5">
                                  {pData.agent.query_history.map((query, qIdx) => (
                                    <li key={qIdx}>{query}</li>
                                  ))}
                                </ol>
                              </div>
                            )}
                        </div>
                      )}

                      {pData.error && (
                        <div className="rounded border border-rose-200 bg-rose-50 p-2.5 text-[11px] text-rose-900">
                          <span className="font-semibold">
                            {pData.error.type ?? "Error"}:{" "}
                          </span>
                          <span>{pData.error.message ?? "Pipeline failure"}</span>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}
