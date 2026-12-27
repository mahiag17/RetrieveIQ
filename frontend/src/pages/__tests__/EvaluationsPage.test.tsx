import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { EvaluationsPage } from "@/pages/EvaluationsPage";
import * as evaluationService from "@/services/evaluationService";
import * as healthService from "@/services/healthService";
import type { EvaluationListResponse, EvaluationRunSummary } from "@/types/evaluation";

const PHASE7_RUN: EvaluationRunSummary = {
  id: "e3fc848a-7be7-47c3-a09f-e985631a8386",
  run_name: "phase7_agent_vs_baseline_retry1",
  status: "completed",
  run_format: "phase7",
  phase: "phase7",
  schema_version: "1.0",
  evaluated_at: "2026-12-23T19:00:00Z",
  created_at: "2026-12-23T18:55:00Z",
  config: { top_k: 10, candidate_k: 20 },
  methods: [],
  pipelines: ["no_agent", "agent"],
  counts: { total_questions: 52, answerable: 45, unanswerable: 7 },
  corpus: { documents: 9, chunks: 2008 },
  has_paired_comparison: true,
  has_per_question: true,
};

const PHASE6_RUN: EvaluationRunSummary = {
  id: "11111111-2222-3333-4444-555555555555",
  run_name: "phase6_baseline",
  status: "completed",
  run_format: "phase6",
  phase: "phase6",
  schema_version: "1.0",
  evaluated_at: "2026-12-20T12:00:00Z",
  created_at: "2026-12-20T11:55:00Z",
  config: { top_k: 10 },
  methods: ["bm25", "dense", "hybrid", "hybrid_rerank"],
  pipelines: [],
  counts: { answerable: 45, unanswerable: 7, relevant_chunk_ids: 71 },
  corpus: { documents: 9, chunks: 2008 },
  has_paired_comparison: false,
  has_per_question: false,
};

function renderEvaluationsPage() {
  return render(
    <MemoryRouter initialEntries={["/evaluations"]}>
      <Routes>
        <Route path="/evaluations" element={<EvaluationsPage />} />
        <Route
          path="/evaluations/:runId"
          element={<div data-testid="detail-route">Evaluation Detail Route</div>}
        />
      </Routes>
    </MemoryRouter>,
  );
}

describe("EvaluationsPage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
  });

  it("loads evaluation runs, renders overview cards, and navigates on row click", async () => {
    const user = userEvent.setup();
    vi.spyOn(evaluationService, "listEvaluations").mockResolvedValue({
      items: [PHASE7_RUN, PHASE6_RUN],
      total: 2,
      limit: 20,
      offset: 0,
    });

    renderEvaluationsPage();

    const recoveredLinks = await screen.findAllByRole("link", {
      name: "phase6_baseline",
    });
    expect(recoveredLinks.length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("phase7_agent_vs_baseline_retry1").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("1 Phase 6 · 1 Phase 7")).toBeInTheDocument();
    expect(screen.getAllByText("52").length).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole("link", { name: "phase6_baseline" }));
    expect(await screen.findByTestId("detail-route")).toBeInTheDocument();
  });

  it("filters runs by status and supports pagination", async () => {
    const user = userEvent.setup();
    const listSpy = vi
      .spyOn(evaluationService, "listEvaluations")
      .mockImplementation(async (params) => {
        if (params?.status === "failed") {
          return { items: [], total: 0, limit: 20, offset: 0 };
        }
        if (params?.offset === 20) {
          return {
            items: [PHASE6_RUN],
            total: 21,
            limit: 20,
            offset: 20,
          };
        }
        return {
          items: [PHASE7_RUN],
          total: 21,
          limit: 20,
          offset: 0,
        } satisfies EvaluationListResponse;
      });

    renderEvaluationsPage();

    await screen.findByRole("button", { name: /Next/i });
    await user.click(screen.getByRole("button", { name: /Next/i }));

    await waitFor(() => {
      expect(listSpy).toHaveBeenCalledWith(
        expect.objectContaining({ offset: 20, limit: 20 }),
      );
    });

    const filterSelect = screen.getByLabelText("Filter evaluations by status");
    await user.selectOptions(filterSelect, "failed");

    expect(
      await screen.findByText('No evaluation runs match status "failed".'),
    ).toBeInTheDocument();
  });

  it("shows error banner when loading fails and retries cleanly", async () => {
    const user = userEvent.setup();
    const listSpy = vi
      .spyOn(evaluationService, "listEvaluations")
      .mockRejectedValueOnce(new Error("Backend unreachable"))
      .mockRejectedValueOnce(new Error("Backend unreachable"))
      .mockRejectedValueOnce(new Error("Backend unreachable"))
      .mockResolvedValue({
        items: [PHASE6_RUN],
        total: 1,
        limit: 20,
        offset: 0,
      });

    renderEvaluationsPage();

    expect(await screen.findByText("Failed to load evaluation runs")).toBeInTheDocument();
    expect(screen.getByText("Backend unreachable")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Retry" }));

    const recoveredLinks = await screen.findAllByRole("link", {
      name: "phase6_baseline",
    });
    expect(recoveredLinks.length).toBeGreaterThanOrEqual(1);
    expect(listSpy.mock.calls.length).toBeGreaterThanOrEqual(4);
  });
});
