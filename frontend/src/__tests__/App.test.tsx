import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { AuthProvider } from "@/contexts/AuthContext";
import * as authService from "@/services/authService";
import { clearAccessToken } from "@/services/authTokenStore";
import * as conversationService from "@/services/conversationService";
import * as documentService from "@/services/documentService";
import * as evaluationService from "@/services/evaluationService";
import * as healthService from "@/services/healthService";
import type { UserPublic } from "@/types/auth";
import type { EvaluationSummary } from "@/types/evaluation";

beforeAll(() => {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

const SAMPLE_USER: UserPublic = {
  id: "user-alice-uuid",
  email: "alice@retrieveiq.local",
  is_active: true,
  role: "user",
  created_at: "2026-12-31T00:00:00Z",
};

function renderWithAuth(
  initialEntries: string[],
  options: { initialToken?: string | null } = {},
) {
  return render(
    <AuthProvider initialToken={options.initialToken ?? null}>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

describe("AppRoutes", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    clearAccessToken();
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
    vi.spyOn(authService, "fetchCurrentUser").mockResolvedValue(SAMPLE_USER);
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

  afterEach(() => {
    clearAccessToken();
  });

  it("redirects unauthenticated users to /login without flashing protected routes", async () => {
    renderWithAuth(["/documents"]);

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(screen.queryByText("Upload Research PDF")).not.toBeInTheDocument();
  });

  it("shows verification loading state while /auth/me initializes and does not flash protected content", async () => {
    let resolveMe!: (user: UserPublic) => void;
    vi.spyOn(authService, "fetchCurrentUser").mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveMe = resolve;
        }),
    );

    renderWithAuth(["/documents"], { initialToken: "runtime-token" });

    expect(await screen.findByText("Verifying session...")).toBeInTheDocument();
    expect(screen.queryByText("Upload Research PDF")).not.toBeInTheDocument();

    resolveMe(SAMPLE_USER);

    expect(
      await screen.findByText("Upload Research PDF"),
    ).toBeInTheDocument();
  });

  it("preserves originally requested route and returns there after login", async () => {
    const user = userEvent.setup();
    vi.spyOn(authService, "loginUser").mockResolvedValue({
      access_token: "fresh-alice-jwt",
      token_type: "bearer",
      expires_in: 1800,
      user: SAMPLE_USER,
    });

    renderWithAuth(["/documents"]);

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();

    await user.type(screen.getByLabelText(/email address/i), "alice@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "StrongPass123!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    await waitFor(() => {
      expect(screen.getByText("Upload Research PDF")).toBeInTheDocument();
    });
  });

  it("redirects / to the Research Assistant chat route when authenticated", async () => {
    renderWithAuth(["/"], { initialToken: "runtime-token" });

    expect(
      await screen.findByText("Start a cited research conversation"),
    ).toBeInTheDocument();
  });

  it("renders the Documents upload page at /documents when authenticated", async () => {
    renderWithAuth(["/documents"], { initialToken: "runtime-token" });

    expect(
      await screen.findByText("Upload Research PDF"),
    ).toBeInTheDocument();
  });

  it("renders Evaluations overview at /evaluations when authenticated", async () => {
    renderWithAuth(["/evaluations"], { initialToken: "runtime-token" });

    expect(
      await screen.findByText("Evaluation Overview"),
    ).toBeInTheDocument();
  });

  it("redirects unauthenticated users from /compare to /login and renders ComparePage when authenticated", async () => {
    const unauth = renderWithAuth(["/compare"]);
    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(screen.queryByText("Select Documents (2–5)")).not.toBeInTheDocument();
    unauth.unmount();

    renderWithAuth(["/compare"], { initialToken: "runtime-token" });
    expect(
      await screen.findByText("Select Documents (2–5)"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /compare documents/i }),
    ).toHaveAttribute("href", "/compare");
  });

  it("renders Evaluation detail route at /evaluations/:runId when authenticated", async () => {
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

    renderWithAuth([`/evaluations/${summary.id}`], { initialToken: "runtime-token" });

    expect(
      await screen.findByRole(
        "heading",
        { name: "smoke_eval_route", level: 1 },
        { timeout: 5000 },
      ),
    ).toBeInTheDocument();
  });

  it("renders 404 NotFoundPage for unknown routes when authenticated", async () => {
    renderWithAuth(["/unknown-route"], { initialToken: "runtime-token" });

    expect(await screen.findByText("404 — Route not found")).toBeInTheDocument();
  });
});
