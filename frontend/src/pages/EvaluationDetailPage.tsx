import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Code2, RefreshCw } from "lucide-react";
import { PerQuestionResultsSection } from "@/components/evaluations/PerQuestionResultsSection";
import { Phase6MetricsSection } from "@/components/evaluations/Phase6MetricsSection";
import { Phase7MetricsSection } from "@/components/evaluations/Phase7MetricsSection";
import { UnknownMetricsSection } from "@/components/evaluations/UnknownMetricsSection";
import { AppLayout } from "@/components/layout/AppLayout";
import {
  Badge,
  Button,
  Card,
  ErrorBanner,
  LoadingState,
} from "@/components/ui";
import {
  extractQuestionCounts,
  formatDateTimeLabel,
  formatIntegerValue,
  getEvaluationStatusTone,
} from "@/lib/evaluationFormat";
import { ApiClientError } from "@/services/apiClient";
import {
  getEvaluationDetail,
  getEvaluationSummary,
} from "@/services/evaluationService";
import type { EvaluationDetail, EvaluationSummary } from "@/types/evaluation";

function formatScalarValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "—";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "number" || typeof value === "string") {
    return String(value);
  }
  return JSON.stringify(value);
}

export function EvaluationDetailPage() {
  const { runId = "" } = useParams<{ runId: string }>();

  const [summary, setSummary] = useState<EvaluationSummary | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  const [showRawJson, setShowRawJson] = useState(false);
  const [rawDetail, setRawDetail] = useState<EvaluationDetail | null>(null);
  const [isRawLoading, setIsRawLoading] = useState(false);
  const [rawError, setRawError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId) {
      return;
    }
    const controller = new AbortController();

    getEvaluationSummary(runId, { signal: controller.signal })
      .then((response) => {
        if (!controller.signal.aborted) {
          setSummary(response);
          setErrorMessage(null);
        }
      })
      .catch((error: unknown) => {
        if (
          !controller.signal.aborted &&
          !(error instanceof ApiClientError && error.isStaleSession)
        ) {
          const message =
            error instanceof Error
              ? error.message
              : "Failed to load evaluation summary.";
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
  }, [runId, refreshTick]);

  const handleRefresh = () => {
    setIsLoading(true);
    setErrorMessage(null);
    setRawDetail(null);
    setRefreshTick((prev) => prev + 1);
  };

  const handleToggleRawJson = () => {
    const nextOpen = !showRawJson;
    setShowRawJson(nextOpen);
    if (nextOpen && !rawDetail && !isRawLoading && runId) {
      setIsRawLoading(true);
      setRawError(null);
      getEvaluationDetail(runId)
        .then((detail) => {
          setRawDetail(detail);
        })
        .catch((error: unknown) => {
          setRawError(
            error instanceof Error
              ? error.message
              : "Failed to load raw evaluation payload.",
          );
        })
        .finally(() => {
          setIsRawLoading(false);
        });
    }
  };

  const counts = extractQuestionCounts(summary?.counts);
  const configEntries = summary?.config ? Object.entries(summary.config) : [];

  return (
    <AppLayout
      title={summary?.run_name ?? "Evaluation Details"}
      subtitle={runId ? `Run ID: ${runId}` : "Evaluation benchmark inspection"}
    >
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Link
            to="/evaluations"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-indigo-700 hover:underline"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back to Evaluations</span>
          </Link>

          <div className="flex items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={handleToggleRawJson}
              leftIcon={<Code2 className="h-3.5 w-3.5" />}
            >
              {showRawJson ? "Hide Raw JSON" : "View Raw JSON"}
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={handleRefresh}
              loading={isLoading}
              leftIcon={<RefreshCw className="h-3.5 w-3.5" />}
            >
              Refresh
            </Button>
          </div>
        </div>

        {isLoading && !summary ? (
          <Card>
            <LoadingState label="Loading evaluation summary…" />
          </Card>
        ) : errorMessage && !summary ? (
          <ErrorBanner
            title="Unable to load evaluation run"
            message={errorMessage}
            onRetry={handleRefresh}
          />
        ) : !summary ? (
          <ErrorBanner
            title="Evaluation run not found"
            message="No evaluation summary was returned for this run ID."
          />
        ) : (
          <>
            {errorMessage && (
              <ErrorBanner
                title="Refresh failed"
                message={errorMessage}
                onRetry={handleRefresh}
              />
            )}

            <Card>
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-lg font-semibold text-slate-900">
                      {summary.run_name}
                    </h2>
                    <Badge tone={getEvaluationStatusTone(summary.status)}>
                      {summary.status}
                    </Badge>
                    <Badge
                      tone={summary.run_format === "phase7" ? "info" : "neutral"}
                    >
                      {summary.run_format}
                    </Badge>
                    {summary.phase && (
                      <Badge tone="neutral">{summary.phase}</Badge>
                    )}
                  </div>
                  <p className="mt-1 font-mono text-xs text-slate-500">
                    ID: {summary.id}
                  </p>
                </div>

                <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:text-right">
                  <div>
                    <dt className="text-slate-500">Evaluated At</dt>
                    <dd className="font-medium text-slate-900">
                      {formatDateTimeLabel(summary.evaluated_at)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Created At</dt>
                    <dd className="font-medium text-slate-900">
                      {formatDateTimeLabel(summary.created_at)}
                    </dd>
                  </div>
                </dl>
              </div>
            </Card>

            <div className="grid gap-4 lg:grid-cols-3">
              <Card title="Benchmark Counts">
                <dl className="grid grid-cols-2 gap-3 text-xs">
                  <div>
                    <dt className="text-slate-500">Total Questions</dt>
                    <dd className="mt-0.5 text-base font-semibold tabular-nums text-slate-900">
                      {formatIntegerValue(counts.total)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Answerable / Unanswerable</dt>
                    <dd className="mt-0.5 text-base font-semibold tabular-nums text-slate-900">
                      {formatIntegerValue(counts.answerable)} /{" "}
                      {formatIntegerValue(counts.unanswerable)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Relevant Chunks</dt>
                    <dd className="mt-0.5 font-medium tabular-nums text-slate-800">
                      {formatIntegerValue(summary.counts?.relevant_chunk_ids)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Qrels Reviewed</dt>
                    <dd className="mt-0.5 font-medium text-slate-800">
                      {summary.qrels_reviewed === null
                        ? "—"
                        : summary.qrels_reviewed
                          ? "Yes"
                          : "No"}
                    </dd>
                  </div>
                </dl>
              </Card>

              <Card title="Corpus & Provenance">
                <dl className="space-y-2 text-xs">
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Documents</dt>
                    <dd className="font-medium tabular-nums text-slate-900">
                      {formatIntegerValue(summary.corpus?.documents)}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Chunks</dt>
                    <dd className="font-medium tabular-nums text-slate-900">
                      {formatIntegerValue(summary.corpus?.chunks)}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Benchmark Version</dt>
                    <dd className="font-mono text-slate-800">
                      {summary.benchmark_version ?? "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Schema Version</dt>
                    <dd className="font-mono text-slate-800">
                      {summary.schema_version ?? "—"}
                    </dd>
                  </div>
                </dl>
              </Card>

              <Card title="Run Configuration">
                {configEntries.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No configuration parameters recorded.
                  </p>
                ) : (
                  <dl className="max-h-40 space-y-1.5 overflow-auto text-xs">
                    {configEntries.map(([key, value]) => (
                      <div key={key} className="flex justify-between gap-3">
                        <dt className="font-mono text-slate-500">{key}</dt>
                        <dd className="break-all text-right font-mono text-slate-900">
                          {formatScalarValue(value)}
                        </dd>
                      </div>
                    ))}
                  </dl>
                )}
              </Card>
            </div>

            {showRawJson && (
              <Card
                title="Raw Evaluation Payload"
                description="Complete JSON response from GET /evaluations/{run_id}."
              >
                {isRawLoading ? (
                  <LoadingState label="Loading raw JSON payload…" />
                ) : rawError ? (
                  <ErrorBanner title="Failed to load raw JSON" message={rawError} />
                ) : (
                  <pre className="max-h-96 overflow-auto rounded-md border border-slate-200 bg-slate-900 p-4 text-[11px] text-slate-100">
                    {JSON.stringify(rawDetail, null, 2)}
                  </pre>
                )}
              </Card>
            )}

            {summary.run_format === "phase6" && summary.methods ? (
              <Phase6MetricsSection methods={summary.methods} />
            ) : summary.run_format === "phase7" && summary.pipelines ? (
              <Phase7MetricsSection
                pipelines={summary.pipelines}
                pairedComparison={summary.paired_comparison}
              />
            ) : (
              <UnknownMetricsSection summary={summary} />
            )}

            {(summary.run_format === "phase6" || summary.run_format === "phase7") &&
              summary.error &&
              Object.keys(summary.error).length > 0 && (
                <Card title="Run Error Diagnostics">
                  <pre className="max-h-60 overflow-auto rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900">
                    {JSON.stringify(summary.error, null, 2)}
                  </pre>
                </Card>
              )}

            <PerQuestionResultsSection
              runId={summary.id}
              runFormat={summary.run_format}
              methods={Object.keys(summary.methods ?? {})}
              pipelines={Object.keys(summary.pipelines ?? {})}
            />
          </>
        )}
      </div>
    </AppLayout>
  );
}
