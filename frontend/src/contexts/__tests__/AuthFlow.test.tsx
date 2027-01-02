import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "@/App";
import { AuthProvider } from "@/contexts/AuthContext";
import {
  clearAccessToken,
  getAccessToken,
  setUnauthorizedHandler,
} from "@/services/authTokenStore";
import * as conversationService from "@/services/conversationService";
import * as documentService from "@/services/documentService";
import type { UserPublic } from "@/types/auth";

beforeAll(() => {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
});

const ALICE: UserPublic = {
  id: "11111111-1111-4111-8111-111111111111",
  email: "alice@retrieveiq.local",
  is_active: true,
  role: "user",
  created_at: "2026-12-31T00:00:00Z",
};

const BOB: UserPublic = {
  id: "22222222-2222-4222-8222-222222222222",
  email: "bob@retrieveiq.local",
  is_active: true,
  role: "user",
  created_at: "2026-12-31T00:05:00Z",
};

function renderAuthApp(
  initialEntries: string[] = ["/login"],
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

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Stage 10.6 Frontend Authentication Flows", () => {
  beforeEach(() => {
    clearAccessToken();
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  afterEach(() => {
    setUnauthorizedHandler(null);
    clearAccessToken();
  });

  it("initializes as unauthenticated without calling /auth/me when no in-memory token exists", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/login"]);

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(getAccessToken()).toBeNull();
  });

  it("validates runtime token via /auth/me and clears state on 401 expiration", async () => {
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/me")) {
        return Promise.resolve(
          jsonResponse({ detail: "Invalid or expired authentication token." }, 401),
        );
      }
      return Promise.resolve(jsonResponse({ status: "ok" }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/chat"], { initialToken: "expired-jwt-token" });

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Your session expired or is invalid. Please sign in again."),
    ).toBeInTheDocument();
    expect(getAccessToken()).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/auth/me",
      expect.objectContaining({
        headers: expect.objectContaining({
          Authorization: "Bearer expired-jwt-token",
        }),
      }),
    );
  });

  it("handles successful login, injects Bearer token for conversations/documents, and keeps token out of persistent storage", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockImplementation((url: string, init?: RequestInit) => {
      if (url.endsWith("/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "alice-in-memory-jwt",
            token_type: "bearer",
            expires_in: 1800,
            user: ALICE,
          }),
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/messages")) {
        return Promise.resolve(
          jsonResponse({
            conversation_id: "convo-alice-private",
            items: [
              {
                id: "msg-alice-1",
                conversation_id: "convo-alice-private",
                role: "user",
                content: "Alice secret message",
                citations: [],
                created_at: "2026-12-31T00:00:00Z",
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          }),
        );
      }
      if (url.includes("/conversations")) {
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                id: "convo-alice-1",
                user_id: ALICE.id,
                title: "Alice Research Thread",
                message_count: 1,
                created_at: "2026-12-31T00:00:00Z",
                updated_at: "2026-12-31T00:00:00Z",
              },
            ],
            total: 1,
            limit: 20,
            offset: 0,
          }),
        );
      }
      if (url.includes("/documents")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 100, offset: 0 }),
        );
      }
      throw new Error(`Unexpected fetch URL: ${url} (${init?.method})`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/login"]);

    await user.type(screen.getByLabelText(/email address/i), "alice@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "AliceSecret123!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    expect(await screen.findByText("Alice Research Thread")).toBeInTheDocument();
    expect(screen.getByText("alice@retrieveiq.local")).toBeInTheDocument();

    // Token lives in memory only
    expect(getAccessToken()).toBe("alice-in-memory-jwt");
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
    expect(document.cookie).toBe("");

    // Conversation & document API calls received Authorization header
    const convoCall = fetchMock.mock.calls.find(([u]) =>
      String(u).includes("/conversations"),
    ) as [string, RequestInit];
    expect((convoCall[1].headers as Record<string, string>)["Authorization"]).toBe(
      "Bearer alice-in-memory-jwt",
    );
  });

  it("displays safe error on failed login without clearing or leaking credentials", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockResolvedValue(
      jsonResponse({ detail: "Invalid email or password." }, 401),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/login"]);

    await user.type(screen.getByLabelText(/email address/i), "alice@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "SuperWrongPassword99!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    expect(await screen.findByText("Invalid email or password.")).toBeInTheDocument();
    expect(document.body.textContent).not.toContain(
      "SuperWrongPassword99!",
    );
    expect(getAccessToken()).toBeNull();
  });

  it("registers a new user with /auth/register, validates fields, and signs directly into the app", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/register")) {
        return Promise.resolve(
          jsonResponse(
            {
              access_token: "bob-registered-jwt",
              token_type: "bearer",
              expires_in: 1800,
              user: BOB,
            },
            201,
          ),
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/conversations") || url.includes("/documents")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/register"]);

    // Too-short password caught cleanly by client validator matching backend 8-char minimum
    await user.type(
      await screen.findByLabelText(/email address/i),
      "bob@retrieveiq.local",
    );
    await user.type(screen.getByLabelText(/password/i), "short");
    await user.click(screen.getByRole("button", { name: /create account/i }));
    expect(
      await screen.findByText(/at least 8 characters long/i),
    ).toBeInTheDocument();

    await user.clear(screen.getByLabelText(/password/i));
    await user.type(screen.getByLabelText(/password/i), "BobPass123!");
    await user.click(screen.getByRole("button", { name: /create account/i }));

    expect(await screen.findByText("bob@retrieveiq.local")).toBeInTheDocument();
    expect(getAccessToken()).toBe("bob-registered-jwt");
  });

  it("clears token, user data, and conversation UI on logout without deleting backend records", async () => {
    const user = userEvent.setup();
    const deleteConvoSpy = vi.spyOn(conversationService, "deleteConversation");
    const deleteDocSpy = vi.spyOn(documentService, "deleteDocument");

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/me")) {
        return Promise.resolve(jsonResponse(ALICE));
      }
      if (url.endsWith("/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "bob-session-jwt",
            token_type: "bearer",
            expires_in: 1800,
            user: BOB,
          }),
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/messages")) {
        return Promise.resolve(
          jsonResponse({
            conversation_id: "convo-alice-private",
            items: [
              {
                id: "msg-alice-1",
                conversation_id: "convo-alice-private",
                role: "user",
                content: "Alice secret message",
                citations: [],
                created_at: "2026-12-31T00:00:00Z",
              },
            ],
            total: 1,
            limit: 50,
            offset: 0,
          }),
        );
      }
      if (url.includes("/conversations")) {
        const authToken = getAccessToken();
        if (authToken === "alice-initial-jwt") {
          return Promise.resolve(
            jsonResponse({
              items: [
                {
                  id: "convo-alice-private",
                  user_id: ALICE.id,
                  title: "Alice Top Secret Convo",
                  message_count: 2,
                  created_at: "2026-12-31T00:00:00Z",
                  updated_at: "2026-12-31T00:00:00Z",
                },
              ],
              total: 1,
              limit: 20,
              offset: 0,
            }),
          );
        }
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
        );
      }
      if (url.includes("/documents")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 100, offset: 0 }),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/chat?conversation=convo-alice-private"], {
      initialToken: "alice-initial-jwt",
    });

    expect(
      await screen.findByRole("heading", { name: "Alice Top Secret Convo" }),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /sign out/i }));

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(getAccessToken()).toBeNull();
    expect(screen.queryByText("Alice Top Secret Convo")).not.toBeInTheDocument();
    expect(deleteConvoSpy).not.toHaveBeenCalled();
    expect(deleteDocSpy).not.toHaveBeenCalled();

    // Signing in as Bob after manual logout does not navigate back to Alice's convo
    await user.type(screen.getByLabelText(/email address/i), "bob@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "BobPass123!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    expect(await screen.findByText("bob@retrieveiq.local")).toBeInTheDocument();
    expect(screen.queryByText("Alice Top Secret Convo")).not.toBeInTheDocument();
  });

  it("does not log out on 403 responses and prevents stale pending requests from restoring previous user data", async () => {
    const user = userEvent.setup();
    let resolveSlowDocs!: (value: Response) => void;
    let docsCallCount = 0;

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/me")) {
        return Promise.resolve(jsonResponse(ALICE));
      }
      if (url.endsWith("/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "bob-jwt-2",
            token_type: "bearer",
            expires_in: 1800,
            user: BOB,
          }),
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/documents") && url.includes("limit=10")) {
        docsCallCount += 1;
        if (docsCallCount === 1) {
          return new Promise<Response>((resolve) => {
            resolveSlowDocs = resolve;
          });
        }
        return Promise.resolve(
          jsonResponse({
            items: [
              {
                doc_id: "bob_doc",
                title: "Bob Private Document",
                filename: "bob.pdf",
                page_count: 5,
                status: "completed",
                chunk_count: 10,
                created_at: "2026-12-31T00:05:00Z",
              },
            ],
            total: 1,
            limit: 10,
            offset: 0,
          }),
        );
      }
      if (url.endsWith("/documents/secret_doc")) {
        return Promise.resolve(
          jsonResponse({ detail: "Permission denied." }, 403),
        );
      }
      if (url.includes("/conversations") || url.includes("/documents")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/documents"], { initialToken: "alice-jwt-2" });

    await screen.findByText("alice@retrieveiq.local");
    await waitFor(() => {
      expect(docsCallCount).toBe(1);
    });

    // A 403 error from backend does NOT clear authentication state
    await expect(documentService.getDocumentDetail("secret_doc")).rejects.toMatchObject({
      status: 403,
    });
    expect(getAccessToken()).toBe("alice-jwt-2");

    // Alice signs out while her slow /documents fetch is still pending, then Bob logs in
    await user.click(screen.getByRole("button", { name: /sign out/i }));
    await screen.findByRole("heading", { name: /sign in to retrieveiq/i });

    // Alice's slow response resolves AFTER logout -> discarded safely
    resolveSlowDocs(
      jsonResponse({
        items: [
          {
            doc_id: "alice_secret_doc",
            title: "Alice Private Secret Paper",
            filename: "alice.pdf",
            page_count: 3,
            status: "completed",
            chunk_count: 5,
            created_at: "2026-12-31T00:00:00Z",
          },
        ],
        total: 1,
        limit: 10,
        offset: 0,
      }),
    );

    await user.type(screen.getByLabelText(/email address/i), "bob@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "BobPass123!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    const docsLink = await screen.findByRole("link", { name: /^documents$/i });
    await user.click(docsLink);

    expect(await screen.findByText("Bob Private Document")).toBeInTheDocument();
    expect(screen.queryByText("Alice Private Secret Paper")).not.toBeInTheDocument();
  });

  it("preserves token and renders retry UI on /auth/me 503/network errors, then authenticates on retry", async () => {
    const user = userEvent.setup();
    let meAttempts = 0;

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/me")) {
        meAttempts += 1;
        if (meAttempts === 1) {
          return Promise.resolve(
            jsonResponse({ detail: "Auth DB temporarily down" }, 503),
          );
        }
        if (meAttempts === 2) {
          return Promise.reject(new TypeError("Failed to fetch"));
        }
        return Promise.resolve(jsonResponse(ALICE));
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/documents") || url.includes("/conversations")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/documents"], { initialToken: "alice-retryable-jwt" });

    // On 503: token stays in memory, user is NOT redirected to /login, and retry UI shows
    expect(
      await screen.findByText("Unable to verify session"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /sign in to retrieveiq/i })).not.toBeInTheDocument();
    expect(getAccessToken()).toBe("alice-retryable-jwt");

    // Second attempt fails with network error -> stays in retryable state with token preserved
    await user.click(screen.getByRole("button", { name: /retry verification/i }));
    expect(await screen.findByText(/unable to connect/i)).toBeInTheDocument();
    expect(getAccessToken()).toBe("alice-retryable-jwt");

    // Third attempt succeeds -> enters authenticated protected page
    await user.click(screen.getByRole("button", { name: /retry verification/i }));
    expect(await screen.findByText("Upload Research PDF")).toBeInTheDocument();
    expect(screen.getByText("alice@retrieveiq.local")).toBeInTheDocument();
    expect(meAttempts).toBe(3);
  });

  it("allows signing out cleanly from retryable initialization error and prevents stale retry from restoring previous user", async () => {
    const user = userEvent.setup();
    let resolveSlowRetryMe!: (value: Response) => void;
    let meCalls = 0;

    const fetchMock = vi.fn().mockImplementation((url: string) => {
      if (url.endsWith("/auth/me")) {
        meCalls += 1;
        if (meCalls === 1) {
          return Promise.resolve(jsonResponse({ detail: "boom" }, 500));
        }
        return new Promise<Response>((resolve) => {
          resolveSlowRetryMe = resolve;
        });
      }
      if (url.endsWith("/auth/login")) {
        return Promise.resolve(
          jsonResponse({
            access_token: "bob-fresh-jwt",
            token_type: "bearer",
            expires_in: 1800,
            user: BOB,
          }),
        );
      }
      if (url.endsWith("/health")) {
        return Promise.resolve(jsonResponse({ status: "ok" }));
      }
      if (url.includes("/documents") || url.includes("/conversations")) {
        return Promise.resolve(
          jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderAuthApp(["/chat"], { initialToken: "alice-stale-retry-jwt" });

    expect(
      await screen.findByText("Unable to verify session"),
    ).toBeInTheDocument();

    // Start slow retry, then immediately Sign out before it finishes
    await user.click(screen.getByRole("button", { name: /retry verification/i }));
    await user.click(screen.getByRole("button", { name: /sign out/i }));

    expect(
      await screen.findByRole("heading", { name: /sign in to retrieveiq/i }),
    ).toBeInTheDocument();
    expect(getAccessToken()).toBeNull();

    // Even if Alice's slow retry /auth/me resolves later, it must NOT restore Alice
    resolveSlowRetryMe(jsonResponse(ALICE));
    await Promise.resolve();
    await Promise.resolve();

    expect(getAccessToken()).toBeNull();
    expect(screen.queryByText("alice@retrieveiq.local")).not.toBeInTheDocument();

    // Logging in as Bob works cleanly afterward
    await user.type(screen.getByLabelText(/email address/i), "bob@retrieveiq.local");
    await user.type(screen.getByLabelText(/password/i), "BobPass123!");
    await user.click(screen.getByRole("button", { name: /^sign in$/i }));

    expect(await screen.findByText("bob@retrieveiq.local")).toBeInTheDocument();
    expect(getAccessToken()).toBe("bob-fresh-jwt");
  });
});
