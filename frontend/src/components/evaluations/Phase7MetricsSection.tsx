import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card } from "@/components/ui";
import {
  formatIntegerValue,
  formatLatencyValue,
  formatMetricValue,
} from "@/lib/evaluationFormat";
import type {
  Phase7PairedComparison,
  Phase7PipelineSummary,
} from "@/types/evaluation";

export interface Phase7MetricsSectionProps {
  pipelines: Record<string, Phase7PipelineSummary>;
  pairedComparison: Phase7PairedComparison | null;
}

const PIPELINE_ORDER = ["no_agent", "agent"];

const PIPELINE_LABELS: Record<string, string> = {
  no_agent: "No Agent (Single-Pass)",
  agent: "Agent (LangGraph)",
};

function sortPipelineKeys(keys: string[]): string[] {
  return [...keys].sort((a, b) => {
    const idxA = PIPELINE_ORDER.indexOf(a);
    const idxB = PIPELINE_ORDER.indexOf(b);
    if (idxA !== -1 && idxB !== -1) {
      return idxA - idxB;
    }
    if (idxA !== -1) {
      return -1;
    }
    if (idxB !== -1) {
      return 1;
    }
    return a.localeCompare(b);
  });
}

function getPipelineLabel(key: string): string {
  return PIPELINE_LABELS[key] ?? key;
}

function toChartNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function formatTooltipMetric(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(4)
    : "—";
}

function formatTooltipMs(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(2)} ms`
    : "—";
}

export function Phase7MetricsSection({
  pipelines,
  pairedComparison,
}: Phase7MetricsSectionProps) {
  const orderedKeys = sortPipelineKeys(Object.keys(pipelines));

  if (orderedKeys.length === 0) {
    return (
      <Card
        title="Phase 7 Pipeline Metrics"
        description="Agent vs No-Agent comparison metrics."
      >
        <p className="text-xs text-slate-500">
          No pipeline metrics were recorded for this run.
        </p>
      </Card>
    );
  }

  const comparisonChartData = orderedKeys.map((key) => {
    const p = pipelines[key];
    return {
      name: getPipelineLabel(key),
      recall10: toChartNumber(p?.retrieval_final_attempt?.recall_at_10),
      hit10: toChartNumber(p?.retrieval_final_attempt?.hit_at_10),
      mrr10: toChartNumber(p?.retrieval_final_attempt?.mrr_at_10),
      validCitations: toChartNumber(p?.citation_quality?.valid_citation_rate),
      abstentionAcc: toChartNumber(p?.abstention_quality?.abstention_accuracy),
    };
  });

  const latencyChartData = orderedKeys.map((key) => {
    const lat = pipelines[key]?.latency?.total_ms;
    return {
      name: getPipelineLabel(key),
      meanMs: toChartNumber(lat?.mean_ms),
      p50Ms: toChartNumber(lat?.p50_ms),
      p95Ms: toChartNumber(lat?.p95_ms),
    };
  });

  const hasCumulativePool = orderedKeys.some(
    (key) => Boolean(pipelines[key]?.retrieval_cumulative_pool),
  );

  const hasRetryDiagnostics = orderedKeys.some(
    (key) => Boolean(pipelines[key]?.agent_retry_diagnostics),
  );

  return (
    <div className="space-y-6">
      <Card
        title="Phase 7 Pipeline Overview"
        description="Completion coverage, final-attempt retrieval, citation validity, abstention accuracy, latency, and Gemini cost."
        noPadding
      >
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-4 py-3">Pipeline</th>
                <th className="px-4 py-3 text-right">Completed</th>
                <th className="px-4 py-3 text-right">Errors</th>
                <th className="px-4 py-3 text-right">Recall@5</th>
                <th className="px-4 py-3 text-right">Recall@10</th>
                <th className="px-4 py-3 text-right">Hit@10</th>
                <th className="px-4 py-3 text-right">MRR@10</th>
                <th className="px-4 py-3 text-right">Valid Citations</th>
                <th className="px-4 py-3 text-right">Abstention Acc</th>
                <th className="px-4 py-3 text-right">Mean Latency</th>
                <th className="px-4 py-3 text-right">Gemini Calls</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {orderedKeys.map((key) => {
                const p = pipelines[key];
                const ret = p?.retrieval_final_attempt;
                return (
                  <tr key={key} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3 font-medium text-slate-900">
                      {getPipelineLabel(key)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatIntegerValue(p?.completed_questions)} /{" "}
                      {formatIntegerValue(p?.total_questions)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatIntegerValue(p?.error_count)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(ret?.recall_at_5)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums font-medium text-slate-900">
                      {formatMetricValue(ret?.recall_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(ret?.hit_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums font-medium text-slate-900">
                      {formatMetricValue(ret?.mrr_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(p?.citation_quality?.valid_citation_rate)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(p?.abstention_quality?.abstention_accuracy)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatLatencyValue(p?.latency?.total_ms?.mean_ms)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatIntegerValue(p?.gemini_cost?.total_calls)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Quality Comparison"
          description="Retrieval, valid citation rate, and abstention accuracy (0–1 scale)."
        >
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={comparisonChartData}
                margin={{ top: 10, right: 12, left: 0, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: "#475569" }}
                />
                <Tooltip formatter={formatTooltipMetric} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recall10" name="Recall@10" fill="#4f46e5" radius={[3, 3, 0, 0]} />
                <Bar dataKey="hit10" name="Hit@10" fill="#0284c7" radius={[3, 3, 0, 0]} />
                <Bar dataKey="mrr10" name="MRR@10" fill="#10b981" radius={[3, 3, 0, 0]} />
                <Bar
                  dataKey="validCitations"
                  name="Valid Citation Rate"
                  fill="#8b5cf6"
                  radius={[3, 3, 0, 0]}
                />
                <Bar
                  dataKey="abstentionAcc"
                  name="Abstention Accuracy"
                  fill="#f59e0b"
                  radius={[3, 3, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card
          title="End-to-End Latency Comparison"
          description="Mean, P50, and P95 total pipeline latency (ms)."
        >
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={latencyChartData}
                margin={{ top: 10, right: 12, left: 0, bottom: 8 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#475569" }} />
                <YAxis tick={{ fontSize: 11, fill: "#475569" }} />
                <Tooltip formatter={formatTooltipMs} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="meanMs" name="Mean (ms)" fill="#64748b" radius={[3, 3, 0, 0]} />
                <Bar dataKey="p50Ms" name="P50 (ms)" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="p95Ms" name="P95 (ms)" fill="#f59e0b" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Answer Quality"
          description="Token/bigram overlap, key fact recall, and numeric recall."
          noPadding
        >
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Metric</th>
                  {orderedKeys.map((key) => (
                    <th key={key} className="px-4 py-2.5 text-right">
                      {getPipelineLabel(key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Answered / Evaluated</td>
                  {orderedKeys.map((key) => {
                    const aq = pipelines[key]?.answer_quality;
                    return (
                      <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                        {formatIntegerValue(aq?.answered_count)} /{" "}
                        {formatIntegerValue(aq?.count)}
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Mean Token F1 (All)</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.answer_quality?.mean_token_f1_all)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Mean Token F1 (Answered)</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(
                        pipelines[key]?.answer_quality?.mean_token_f1_answered_only,
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Mean Bigram F1 (All)</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.answer_quality?.mean_bigram_f1_all)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Key Fact Recall (All)</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(
                        pipelines[key]?.answer_quality?.mean_key_fact_recall_all,
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Numeric Recall</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.answer_quality?.mean_numeric_recall)}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </Card>

        <Card
          title="Citation & Abstention Quality"
          description="Provenance validity, grounding precision, and answerable vs unanswerable abstention rates."
          noPadding
        >
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Metric</th>
                  {orderedKeys.map((key) => (
                    <th key={key} className="px-4 py-2.5 text-right">
                      {getPipelineLabel(key)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Valid Citation Rate</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.citation_quality?.valid_citation_rate)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Citation Page Precision</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(
                        pipelines[key]?.citation_quality?.citation_page_precision,
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Citation Qrels Precision</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(
                        pipelines[key]?.citation_quality?.citation_qrels_chunk_precision,
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Uncited Answer Rate</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.citation_quality?.uncited_answer_rate)}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">
                    Unanswerable Abstention Rate
                  </td>
                  {orderedKeys.map((key) => {
                    const ab = pipelines[key]?.abstention_quality;
                    return (
                      <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                        {formatMetricValue(ab?.unanswerable_abstention_rate)} (
                        {formatIntegerValue(ab?.correct_unanswerable_abstentions)}/
                        {formatIntegerValue(ab?.unanswerable_total)})
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">False Abstention Rate</td>
                  {orderedKeys.map((key) => {
                    const ab = pipelines[key]?.abstention_quality;
                    return (
                      <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                        {formatMetricValue(ab?.false_abstention_rate)} (
                        {formatIntegerValue(ab?.false_abstentions)}/
                        {formatIntegerValue(ab?.answerable_total)})
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Abstention F1</td>
                  {orderedKeys.map((key) => (
                    <td key={key} className="px-4 py-2.5 text-right tabular-nums">
                      {formatMetricValue(pipelines[key]?.abstention_quality?.abstention_f1)}
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      {(hasCumulativePool || hasRetryDiagnostics) && (
        <div className="grid gap-6 lg:grid-cols-2">
          {hasCumulativePool && (
            <Card
              title="Cumulative Pool Retrieval"
              description="Full chunk pool recall across all retrieval attempts."
              noPadding
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                    <tr>
                      <th className="px-4 py-2.5">Pipeline</th>
                      <th className="px-4 py-2.5 text-right">Recall@5</th>
                      <th className="px-4 py-2.5 text-right">Recall@10</th>
                      <th className="px-4 py-2.5 text-right">Full Pool Recall</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {orderedKeys.map((key) => {
                      const pool = pipelines[key]?.retrieval_cumulative_pool;
                      return (
                        <tr key={key}>
                          <td className="px-4 py-2.5 font-medium text-slate-900">
                            {getPipelineLabel(key)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(pool?.recall_at_5)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(pool?.recall_at_10)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums font-medium">
                            {formatMetricValue(pool?.full_pool_recall)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          {hasRetryDiagnostics && (
            <Card
              title="Agent Retry & Gemini Cost Diagnostics"
              description="Query rewriting frequency, recovery rate, and LLM call counts."
              noPadding
            >
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                    <tr>
                      <th className="px-4 py-2.5">Pipeline</th>
                      <th className="px-4 py-2.5 text-right">1st-Pass Sufficient</th>
                      <th className="px-4 py-2.5 text-right">Retry Triggered</th>
                      <th className="px-4 py-2.5 text-right">Avg Attempts</th>
                      <th className="px-4 py-2.5 text-right">Avg Calls / Query</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {orderedKeys.map((key) => {
                      const retry = pipelines[key]?.agent_retry_diagnostics;
                      const cost = pipelines[key]?.gemini_cost;
                      return (
                        <tr key={key}>
                          <td className="px-4 py-2.5 font-medium text-slate-900">
                            {getPipelineLabel(key)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(retry?.answerable_first_pass_sufficiency_rate)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(retry?.answerable_retry_triggered_rate)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(retry?.avg_retrieval_attempts_all, 2)}
                          </td>
                          <td className="px-4 py-2.5 text-right tabular-nums">
                            {formatMetricValue(cost?.avg_calls_per_query, 2)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>
      )}

      {pairedComparison && (
        <Card
          title="Paired Comparison (Common OK Questions)"
          description={`Side-by-side comparison on ${formatIntegerValue(
            pairedComparison.common_ok_question_count,
          )} common completed questions (${formatIntegerValue(
            pairedComparison.common_answerable_count,
          )} answerable, ${formatIntegerValue(
            pairedComparison.common_unanswerable_count,
          )} unanswerable).`}
          noPadding
        >
          <div className="border-b border-slate-100 px-4 py-2.5 text-xs text-slate-600">
            Pipeline errors present in paired subset check:{" "}
            <span className="font-medium text-slate-900">
              {pairedComparison.has_pipeline_errors ? "Yes" : "No"}
            </span>
            {pairedComparison.excluded_question_ids?.union &&
              pairedComparison.excluded_question_ids.union.length > 0 && (
                <span className="ml-3">
                  Excluded: {pairedComparison.excluded_question_ids.union.join(", ")}
                </span>
              )}
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Metric</th>
                  <th className="px-4 py-2.5 text-right">No Agent</th>
                  <th className="px-4 py-2.5 text-right">Agent (Final)</th>
                  <th className="px-4 py-2.5 text-right">Agent (Pool)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Recall@10</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(pairedComparison.no_agent?.retrieval?.recall_at_10)}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.retrieval_final_attempt?.recall_at_10,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.retrieval_cumulative_pool?.recall_at_10,
                    )}
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">MRR@10</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(pairedComparison.no_agent?.retrieval?.mrr_at_10)}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.retrieval_final_attempt?.mrr_at_10,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.retrieval_cumulative_pool?.mrr_at_10,
                    )}
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Mean Token F1 (All)</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.no_agent?.answer_quality?.mean_token_f1_all,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.answer_quality?.mean_token_f1_all,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right text-slate-400">—</td>
                </tr>
                <tr>
                  <td className="px-4 py-2.5 text-slate-700">Abstention Accuracy</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.no_agent?.abstention_quality?.abstention_accuracy,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right tabular-nums">
                    {formatMetricValue(
                      pairedComparison.agent?.abstention_quality?.abstention_accuracy,
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right text-slate-400">—</td>
                </tr>
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}
