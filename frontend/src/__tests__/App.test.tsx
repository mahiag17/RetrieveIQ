import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import * as conversationService from "@/services/conversationService";
import * as documentService from "@/services/documentService";
import * as evaluationService from "@/services/evaluationService";
import * as healthService from "@/services/healthService";
import type { EvaluationSummary } from "@/types/evaluation";

beforeAll(() => {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

describe("AppRoutes", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
    vi.spyOn(evaluationService, "listEvaluations").mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
  });

  it("redirects / to the Research Assistant chat route", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText("Start a cited research conversation"),
    ).toBeInTheDocument();
  });

  it("renders the Documents upload page at /documents", async () => {
    render(
      <MemoryRouter initialEntries={["/documents"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText("Upload Research PDF"),
    ).toBeInTheDocument();
  });

  it("renders Evaluations overview at /evaluations", async () => {
    render(
      <MemoryRouter initialEntries={["/evaluations"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText("Evaluation Overview"),
    ).toBeInTheDocument();
  });

  it("renders Evaluation detail route at /evaluations/:runId", async () => {
    const summary: EvaluationSummary = {
      id: "e3fc848a-7be7-47c3-a09f-e985631a8386",
      run_name: "smoke_eval_route",
      status: "completed",
      run_format: "unknown",
      phase: null,
      run_status: "completed",
      schema_version: null,
      evaluated_at: null,
      created_at: "2026-12-27T00:00:00Z",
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
      error: null,
      extra_metrics: {},
    };
    vi.spyOn(evaluationService, "getEvaluationSummary").mockResolvedValue(summary);
    vi.spyOn(evaluationService, "getEvaluationQuestions").mockResolvedValue({
      run_id: summary.id,
      run_name: summary.run_name,
      status: "completed",
      run_format: "unknown",
      available: false,
      message: "Unavailable",
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });

    render(
      <MemoryRouter initialEntries={[`/evaluations/${summary.id}`]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(
      await screen.findByRole(
        "heading",
        { name: "smoke_eval_route", level: 1 },
        { timeout: 5000 },
      ),
    ).toBeInTheDocument();
  });

  it("renders 404 NotFoundPage for unknown routes", async () => {
    render(
      <MemoryRouter initialEntries={["/unknown-route"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(await screen.findByText("404 — Route not found")).toBeInTheDocument();
  });
});
