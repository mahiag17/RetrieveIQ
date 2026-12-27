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
import type { Phase6MethodSummary } from "@/types/evaluation";

export interface Phase6MetricsSectionProps {
  methods: Record<string, Phase6MethodSummary>;
}

const METHOD_ORDER = ["bm25", "dense", "hybrid", "hybrid_rerank"];

const METHOD_LABELS: Record<string, string> = {
  bm25: "BM25",
  dense: "Dense",
  hybrid: "Hybrid (RRF)",
  hybrid_rerank: "Hybrid + Rerank",
};

function sortMethodKeys(keys: string[]): string[] {
  return [...keys].sort((a, b) => {
    const idxA = METHOD_ORDER.indexOf(a);
    const idxB = METHOD_ORDER.indexOf(b);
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

function getMethodLabel(methodKey: string): string {
  return METHOD_LABELS[methodKey] ?? methodKey;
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

export function Phase6MetricsSection({ methods }: Phase6MetricsSectionProps) {
  const orderedKeys = sortMethodKeys(Object.keys(methods));

  if (orderedKeys.length === 0) {
    return (
      <Card
        title="Retrieval Method Comparison"
        description="Phase 6 benchmark metrics across retrieval strategies."
      >
        <p className="text-xs text-slate-500">
          No retrieval method metrics were recorded for this run.
        </p>
      </Card>
    );
  }

  const retrievalChartData = orderedKeys.map((key) => {
    const m = methods[key]?.metrics;
    return {
      name: getMethodLabel(key),
      recall5: toChartNumber(m?.recall_at_5),
      recall10: toChartNumber(m?.recall_at_10),
      hit5: toChartNumber(m?.hit_at_5),
      hit10: toChartNumber(m?.hit_at_10),
      mrr10: toChartNumber(m?.mrr_at_10),
    };
  });

  const latencyChartData = orderedKeys.map((key) => {
    const lat = methods[key]?.latency?.answerable_ms;
    return {
      name: getMethodLabel(key),
      meanMs: toChartNumber(lat?.mean_ms),
      p50Ms: toChartNumber(lat?.p50_ms),
      p95Ms: toChartNumber(lat?.p95_ms),
    };
  });

  const questionTypeSet = new Set<string>();
  for (const key of orderedKeys) {
    const byType = methods[key]?.metrics?.by_question_type;
    if (byType && typeof byType === "object") {
      for (const qType of Object.keys(byType)) {
        questionTypeSet.add(qType);
      }
    }
  }
  const questionTypes = Array.from(questionTypeSet).sort();

  const hasUnanswerableDiagnostics = orderedKeys.some(
    (key) => Boolean(methods[key]?.unanswerable_diagnostics),
  );

  return (
    <div className="space-y-6">
      <Card
        title="Phase 6 Retrieval Method Comparison"
        description="Full-corpus retrieval quality and steady-state latency across evaluated methods."
        noPadding
      >
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="px-4 py-3">Method</th>
                <th className="px-4 py-3 text-right">Count</th>
                <th className="px-4 py-3 text-right">Recall@5</th>
                <th className="px-4 py-3 text-right">Recall@10</th>
                <th className="px-4 py-3 text-right">Hit@5</th>
                <th className="px-4 py-3 text-right">Hit@10</th>
                <th className="px-4 py-3 text-right">MRR@10</th>
                <th className="px-4 py-3 text-right">Mean Latency</th>
                <th className="px-4 py-3 text-right">P50 Latency</th>
                <th className="px-4 py-3 text-right">P95 Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {orderedKeys.map((key) => {
                const entry = methods[key];
                const m = entry?.metrics;
                const lat = entry?.latency?.answerable_ms;
                return (
                  <tr key={key} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3 font-medium text-slate-900">
                      <div>{getMethodLabel(key)}</div>
                      {entry?.warmup?.warmup_runs !== undefined && (
                        <div className="mt-0.5 text-[11px] font-normal text-slate-500">
                          Warmup: {entry.warmup.warmup_runs} runs
                          {entry.warmup.classification
                            ? ` (${entry.warmup.classification})`
                            : ""}
                        </div>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatIntegerValue(m?.count)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(m?.recall_at_5)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums font-medium text-slate-900">
                      {formatMetricValue(m?.recall_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(m?.hit_at_5)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatMetricValue(m?.hit_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums font-medium text-slate-900">
                      {formatMetricValue(m?.mrr_at_10)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatLatencyValue(lat?.mean_ms)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatLatencyValue(lat?.p50_ms)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                      {formatLatencyValue(lat?.p95_ms)}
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
          title="Retrieval Accuracy Metrics"
          description="Recall@5, Recall@10, Hit@5, Hit@10, and MRR@10 on a 0–1 scale."
        >
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height={280}>
              <BarChart
                data={retrievalChartData}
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
                <Bar dataKey="recall5" name="Recall@5" fill="#6366f1" radius={[3, 3, 0, 0]} />
                <Bar dataKey="recall10" name="Recall@10" fill="#4338ca" radius={[3, 3, 0, 0]} />
                <Bar dataKey="hit5" name="Hit@5" fill="#0ea5e9" radius={[3, 3, 0, 0]} />
                <Bar dataKey="hit10" name="Hit@10" fill="#0284c7" radius={[3, 3, 0, 0]} />
                <Bar dataKey="mrr10" name="MRR@10" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card
          title="Retrieval Latency Comparison"
          description="Mean, P50, and P95 query latency (ms) on answerable questions."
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

      {questionTypes.length > 0 && (
        <Card
          title="Recall@10 & MRR@10 by Question Type"
          description="Breakdown across benchmark question categories."
          noPadding
        >
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Question Type</th>
                  {orderedKeys.map((key) => (
                    <th key={key} className="px-4 py-2.5 text-right">
                      {getMethodLabel(key)} (R@10 / MRR)
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {questionTypes.map((qType) => (
                  <tr key={qType}>
                    <td className="px-4 py-2.5 font-medium capitalize text-slate-900">
                      {qType}
                    </td>
                    {orderedKeys.map((key) => {
                      const slice = methods[key]?.metrics?.by_question_type?.[qType];
                      return (
                        <td
                          key={key}
                          className="px-4 py-2.5 text-right tabular-nums text-slate-700"
                        >
                          {formatMetricValue(slice?.recall_at_10)} /{" "}
                          {formatMetricValue(slice?.mrr_at_10)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {hasUnanswerableDiagnostics && (
        <Card
          title="Unanswerable Query Score Diagnostics"
          description="Top-1 score distribution on unanswerable queries compared against answerable queries."
          noPadding
        >
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-4 py-2.5">Method</th>
                  <th className="px-4 py-2.5 text-right">Unanswerable Count</th>
                  <th className="px-4 py-2.5 text-right">Unans. Mean Top-1 Score</th>
                  <th className="px-4 py-2.5 text-right">Unans. Max Top-1 Score</th>
                  <th className="px-4 py-2.5 text-right">Ans. Mean Top-1 Score</th>
                  <th className="px-4 py-2.5 text-right">Unans. Mean Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {orderedKeys.map((key) => {
                  const diag = methods[key]?.unanswerable_diagnostics;
                  return (
                    <tr key={key}>
                      <td className="px-4 py-2.5 font-medium text-slate-900">
                        {getMethodLabel(key)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatIntegerValue(diag?.question_count)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatMetricValue(diag?.top1_score_stats?.mean)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatMetricValue(diag?.top1_score_stats?.max)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatMetricValue(diag?.answerable_top1_score_stats?.mean)}
                      </td>
                      <td className="px-4 py-2.5 text-right tabular-nums text-slate-700">
                        {formatLatencyValue(diag?.latency?.mean_ms)}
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
  );
}
