import { AlertTriangle } from "lucide-react";
import { Card, EmptyState } from "@/components/ui";
import type { EvaluationSummary } from "@/types/evaluation";

export interface UnknownMetricsSectionProps {
  summary: EvaluationSummary;
}

export function UnknownMetricsSection({ summary }: UnknownMetricsSectionProps) {
  const hasError = summary.error && Object.keys(summary.error).length > 0;
  const hasExtraMetrics =
    summary.extra_metrics && Object.keys(summary.extra_metrics).length > 0;

  return (
    <div className="space-y-4">
      {hasError && (
        <Card
          title="Recorded Run Error"
          description="Failure diagnostics recorded for this evaluation run."
        >
          <pre className="max-h-64 overflow-auto rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900">
            {JSON.stringify(summary.error, null, 2)}
          </pre>
        </Card>
      )}

      {hasExtraMetrics ? (
        <Card
          title="Additional Recorded Metrics"
          description="Unstructured metrics captured by this evaluation run."
        >
          <pre className="max-h-80 overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 text-xs text-slate-800">
            {JSON.stringify(summary.extra_metrics, null, 2)}
          </pre>
        </Card>
      ) : (
        <EmptyState
          icon={<AlertTriangle className="h-5 w-5" />}
          title="Structured comparison metrics unavailable"
          description="This evaluation run does not contain standard Phase 6 retrieval method summaries or Phase 7 pipeline comparison metrics."
        />
      )}
    </div>
  );
}
