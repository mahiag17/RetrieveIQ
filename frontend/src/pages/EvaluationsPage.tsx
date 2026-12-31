import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { BarChart3, RefreshCw } from "lucide-react";
import { AppLayout } from "@/components/layout/AppLayout";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
  Pagination,
} from "@/components/ui";
import {
  extractQuestionCounts,
  formatDateTimeLabel,
  formatIntegerValue,
  getEvaluationStatusTone,
  shortenRunId,
} from "@/lib/evaluationFormat";
import { ApiClientError } from "@/services/apiClient";
import { listEvaluations } from "@/services/evaluationService";
import type {
  EvaluationListResponse,
  EvaluationRunFormat,
  EvaluationRunSummary,
} from "@/types/evaluation";

const PAGE_LIMIT = 20;

const STATUS_OPTIONS = [
  { value: "", label: "All Statuses" },
  { value: "completed", label: "Completed" },
  { value: "completed_with_errors", label: "Completed with Errors" },
  { value: "running", label: "Running" },
  { value: "failed", label: "Failed" },
  { value: "pending", label: "Pending" },
];

function formatRunFormatLabel(format: EvaluationRunFormat): string {
  switch (format) {
    case "phase6":
      return "Phase 6 (Retrieval)";
    case "phase7":
      return "Phase 7 (Agent vs Baseline)";
    default:
      return "Unknown";
  }
}

function getScopeItems(run: EvaluationRunSummary): string[] {
  if (run.run_format === "phase7" && run.pipelines.length > 0) {
    return run.pipelines;
  }
  if (run.methods.length > 0) {
    return run.methods;
  }
  if (run.pipelines.length > 0) {
    return run.pipelines;
  }
  return [];
}

export function EvaluationsPage() {
  const navigate = useNavigate();
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState("");
  const [refreshTick, setRefreshTick] = useState(0);

  const [listData, setListData] = useState<EvaluationListResponse | null>(null);
  const [overviewData, setOverviewData] = useState<EvaluationListResponse | null>(null);
  const [completedCount, setCompletedCount] = useState<number | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();

    Promise.all([
      listEvaluations({
        limit: PAGE_LIMIT,
        offset,
        status: statusFilter || undefined,
        signal: controller.signal,
      }),
      listEvaluations({
        limit: 100,
        offset: 0,
        signal: controller.signal,
      }),
      listEvaluations({
        limit: 1,
        offset: 0,
        status: "completed",
        signal: controller.signal,
      }),
    ])
      .then(([pagedResponse, allResponse, completedResponse]) => {
        if (!controller.signal.aborted) {
          setListData(pagedResponse);
          setOverviewData(allResponse);
          setCompletedCount(completedResponse.total);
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
              : "Failed to load evaluation runs.";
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
  }, [offset, statusFilter, refreshTick]);

  const handleRefresh = () => {
    setIsLoading(true);
    setErrorMessage(null);
    setRefreshTick((prev) => prev + 1);
  };

  const handleStatusChange = (nextStatus: string) => {
    setIsLoading(true);
    setOffset(0);
    setStatusFilter(nextStatus);
  };

  const handlePageChange = (nextOffset: number) => {
    setIsLoading(true);
    setOffset(nextOffset);
  };

  const overviewItems = overviewData?.items ?? [];
  const totalRuns = overviewData?.total ?? listData?.total ?? null;
  const phase6Count = overviewItems.filter((item) => item.run_format === "phase6").length;
  const phase7Count = overviewItems.filter((item) => item.run_format === "phase7").length;
  const latestRun = overviewItems[0] ?? listData?.items[0] ?? null;

  return (
    <AppLayout
      title="Evaluations"
      subtitle="Compare Phase 6 retrieval benchmarks and Phase 7 LangGraph agent evaluations."
    >
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Evaluation Overview
            </h2>
            <p className="text-xs text-slate-500">
              Read-only inspection of persisted PostgreSQL evaluation runs.
            </p>
          </div>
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

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Card>
            <p className="text-xs font-medium text-slate-500">Total Runs</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-slate-900">
              {formatIntegerValue(totalRuns)}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Persisted benchmark evaluations
            </p>
          </Card>

          <Card>
            <p className="text-xs font-medium text-slate-500">Completed Runs</p>
            <p className="mt-1 text-2xl font-semibold tabular-nums text-emerald-700">
              {formatIntegerValue(completedCount)}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Status: completed
            </p>
          </Card>

          <Card>
            <p className="text-xs font-medium text-slate-500">Run Formats</p>
            <p className="mt-1 text-lg font-semibold tabular-nums text-slate-900">
              {overviewData ? `${phase6Count} Phase 6 · ${phase7Count} Phase 7` : "—"}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Retrieval baseline vs Agent runs
            </p>
          </Card>

          <Card>
            <p className="text-xs font-medium text-slate-500">Latest Run</p>
            {latestRun ? (
              <>
                <div className="mt-1 flex items-center gap-2">
                  <Link
                    to={`/evaluations/${latestRun.id}`}
                    className="truncate text-sm font-semibold text-indigo-700 hover:underline"
                  >
                    {latestRun.run_name}
                  </Link>
                </div>
                <div className="mt-1.5 flex items-center gap-2">
                  <Badge tone={getEvaluationStatusTone(latestRun.status)}>
                    {latestRun.status}
                  </Badge>
                  <span className="text-[11px] text-slate-500">
                    {formatDateTimeLabel(latestRun.evaluated_at ?? latestRun.created_at)}
                  </span>
                </div>
              </>
            ) : (
              <p className="mt-1 text-sm text-slate-400">—</p>
            )}
          </Card>
        </div>

        {errorMessage && (
          <ErrorBanner
            title="Failed to load evaluation runs"
            message={errorMessage}
            onRetry={handleRefresh}
          />
        )}

        <Card
          title="Evaluation Runs"
          description="Select any run row to inspect detailed metrics, charts, and per-question diagnostics."
          action={
            <div className="flex items-center gap-2">
              <label className="sr-only" htmlFor="evaluation-status-filter">
                Filter evaluations by status
              </label>
              <select
                id="evaluation-status-filter"
                aria-label="Filter evaluations by status"
                value={statusFilter}
                onChange={(event) => handleStatusChange(event.target.value)}
                className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
              >
                {STATUS_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          }
          noPadding
        >
          {isLoading && !listData ? (
            <div className="p-5">
              <LoadingState mode="skeleton" rows={4} label="Loading evaluation runs…" />
            </div>
          ) : !listData || listData.items.length === 0 ? (
            <div className="p-5">
              <EmptyState
                icon={<BarChart3 className="h-5 w-5" />}
                title="No evaluation runs found"
                description={
                  statusFilter
                    ? `No evaluation runs match status "${statusFilter}".`
                    : "Run the offline Phase 6 or Phase 7 evaluation scripts to populate benchmark metrics."
                }
              />
            </div>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                    <tr>
                      <th className="px-4 py-3">Run Name</th>
                      <th className="px-4 py-3">Run ID</th>
                      <th className="px-4 py-3">Format</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3 text-right">Questions</th>
                      <th className="px-4 py-3">Methods / Pipelines</th>
                      <th className="px-4 py-3">Evaluated</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {listData.items.map((run) => {
                      const counts = extractQuestionCounts(run.counts);
                      const scopeItems = getScopeItems(run);
                      return (
                        <tr
                          key={run.id}
                          onClick={() => navigate(`/evaluations/${run.id}`)}
                          className="cursor-pointer transition-colors hover:bg-indigo-50/40"
                        >
                          <td className="px-4 py-3 font-medium text-indigo-700">
                            <Link
                              to={`/evaluations/${run.id}`}
                              onClick={(event) => event.stopPropagation()}
                              className="hover:underline"
                            >
                              {run.run_name}
                            </Link>
                          </td>
                          <td
                            className="px-4 py-3 font-mono text-[11px] text-slate-500"
                            title={run.id}
                          >
                            {shortenRunId(run.id)}
                          </td>
                          <td className="px-4 py-3">
                            <Badge
                              tone={
                                run.run_format === "phase7"
                                  ? "info"
                                  : run.run_format === "phase6"
                                    ? "neutral"
                                    : "pending"
                              }
                            >
                              {formatRunFormatLabel(run.run_format)}
                            </Badge>
                          </td>
                          <td className="px-4 py-3">
                            <Badge tone={getEvaluationStatusTone(run.status)}>
                              {run.status}
                            </Badge>
                          </td>
                          <td className="px-4 py-3 text-right tabular-nums text-slate-700">
                            {counts.total !== null ? (
                              <span>
                                {counts.total}
                                {counts.answerable !== null &&
                                  counts.unanswerable !== null && (
                                    <span className="ml-1 text-[11px] text-slate-500">
                                      ({counts.answerable}/{counts.unanswerable})
                                    </span>
                                  )}
                              </span>
                            ) : (
                              "—"
                            )}
                          </td>
                          <td className="px-4 py-3">
                            {scopeItems.length > 0 ? (
                              <div className="flex flex-wrap gap-1">
                                {scopeItems.map((entry) => (
                                  <span
                                    key={entry}
                                    className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-700"
                                  >
                                    {entry}
                                  </span>
                                ))}
                              </div>
                            ) : (
                              <span className="text-slate-400">—</span>
                            )}
                          </td>
                          <td className="px-4 py-3 text-slate-600">
                            {formatDateTimeLabel(run.evaluated_at ?? run.created_at)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <Pagination
                total={listData.total}
                limit={listData.limit}
                offset={listData.offset}
                onPageChange={handlePageChange}
                disabled={isLoading}
              />
            </>
          )}
        </Card>
      </div>
    </AppLayout>
  );
}
