import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiClientError, apiGet, apiPost } from "@/services/apiClient";
import {
  clearAccessToken,
  getAccessToken,
  setAccessToken,
  setUnauthorizedHandler,
} from "@/services/authTokenStore";
import { uploadDocument } from "@/services/documentService";

describe("apiClient & documentService", () => {
  afterEach(() => {
    setUnauthorizedHandler(null);
    clearAccessToken();
  });

  it("sends FormData without setting manual Content-Type boundary", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          doc_id: "paper_1",
          title: "Paper 1",
          filename: "paper_1.pdf",
          page_count: 5,
          status: "pending",
          message: "Queued",
          created_at: "2026-12-27T00:00:00Z",
        }),
        {
          status: 202,
          headers: { "Content-Type": "application/json" },
        },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["%PDF-1.7"], "paper_1.pdf", {
      type: "application/pdf",
    });
    const res = await uploadDocument({ file, docId: "paper_1", title: "Paper 1" });

    expect(res.doc_id).toBe("paper_1");
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/documents");
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
    expect(
      (init.headers as Record<string, string>)["Content-Type"],
    ).toBeUndefined();
  });

  it("parses backend { detail } error responses into ApiClientError", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Duplicate doc_id 'paper_1'." }), {
        status: 409,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await expect(apiPost("/documents", { test: true })).rejects.toMatchObject({
      name: "ApiClientError",
      status: 409,
      message: "Duplicate doc_id 'paper_1'.",
    });
  });

  it("maps network failures to readable ApiClientError", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    vi.stubGlobal("fetch", fetchMock);

    await expect(apiGet("/documents")).rejects.toBeInstanceOf(ApiClientError);
    await expect(apiGet("/documents")).rejects.toMatchObject({
      isNetworkError: true,
      message: expect.stringMatching(/unable to connect/i),
    });
  });

  it("injects Authorization Bearer header from memory-only store without browser persistence", async () => {
    setAccessToken("jwt-secret-memory-token");
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ items: [], total: 0, limit: 20, offset: 0 }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await apiGet("/documents");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect((init.headers as Record<string, string>)["Authorization"]).toBe(
      "Bearer jwt-secret-memory-token",
    );
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it("notifies unauthorized handler on 401 but keeps session on 403/404/422/500 and hides 500 details", async () => {
    setAccessToken("valid-token");
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);

    for (const statusCode of [403, 404, 422, 500]) {
      vi.stubGlobal(
        "fetch",
        vi.fn().mockResolvedValue(
          new Response(
            statusCode === 500
              ? "Traceback: raw sqlite secret detail"
              : JSON.stringify({ detail: `Error ${statusCode}` }),
            {
              status: statusCode,
              headers: {
                "Content-Type":
                  statusCode === 500 ? "text/plain" : "application/json",
              },
            },
          ),
        ),
      );
      await expect(apiGet("/documents")).rejects.toBeInstanceOf(ApiClientError);
      expect(onUnauthorized).not.toHaveBeenCalled();
      expect(getAccessToken()).toBe("valid-token");
    }

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response("Traceback: raw internal error", { status: 500 }),
      ),
    );
    await expect(apiGet("/documents")).rejects.toMatchObject({
      status: 500,
      message: "An unexpected server error occurred. Please try again later.",
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Token expired" }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    await expect(apiGet("/documents")).rejects.toMatchObject({
      status: 401,
      message: "Token expired",
    });
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it("rejects stale in-flight response and ignores its 401 after logout or user switch", async () => {
    setAccessToken("alice-token");
    const onUnauthorized = vi.fn();
    setUnauthorizedHandler(onUnauthorized);

    let resolveFetch!: (value: Response) => void;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            resolveFetch = resolve;
          }),
      ),
    );

    const pending = apiGet("/documents");

    // User switches session before Alice's fetch settles.
    setAccessToken("bob-token");

    resolveFetch(
      new Response(JSON.stringify({ detail: "Alice expired" }), {
        status: 401,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(pending).rejects.toMatchObject({
      isStaleSession: true,
    });
    expect(onUnauthorized).not.toHaveBeenCalled();
    expect(getAccessToken()).toBe("bob-token");
  });

  it("sanitizes 500 JSON/text payloads and 503 arbitrary details while preserving 413 and 4xx errors", async () => {
    const leakySqlDetail =
      "OperationalError: FATAL password authentication failed for postgresql://admin:s3cr3t@db/retrieveiq SELECT * FROM users";

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: leakySqlDetail }), {
          status: 500,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    await expect(apiGet("/documents")).rejects.toMatchObject({
      status: 500,
      message: "An unexpected server error occurred. Please try again later.",
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "internal redis DSN secret-token" }), {
          status: 503,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    await expect(apiGet("/documents")).rejects.toMatchObject({
      status: 503,
      message:
        "Backend service is temporarily unavailable. Check database or storage health.",
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Ignore me on 413" }), {
          status: 413,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );
    await expect(apiPost("/documents", {})).rejects.toMatchObject({
      status: 413,
      message: "Uploaded file exceeds the backend size limit.",
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: [{ msg: "doc_id must match allowed slug format." }],
          }),
          {
            status: 422,
            headers: { "Content-Type": "application/json" },
          },
        ),
      ),
    );
    await expect(apiPost("/documents", {})).rejects.toMatchObject({
      status: 422,
      message: "doc_id must match allowed slug format.",
    });
  });

  it("enforces request timeout and external abort across response body parsing and cleans up timers/listeners", async () => {
    const clearTimeoutSpy = vi.spyOn(window, "clearTimeout");

    // 1. Timeout during stalled response.json() parsing
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        statusText: "OK",
        headers: new Headers({ "content-type": "application/json" }),
        json: () => new Promise(() => {}),
        text: () => Promise.resolve(""),
      } as unknown as Response),
    );

    await expect(apiGet("/documents", { timeoutMs: 25 })).rejects.toMatchObject({
      isNetworkError: true,
      isTimeout: true,
      message: "Request timed out while waiting for the backend.",
    });
    expect(clearTimeoutSpy).toHaveBeenCalled();

    // 2. External abort during stalled response.json() removes external listener cleanly
    const externalController = new AbortController();
    const removeSpy = vi.spyOn(externalController.signal, "removeEventListener");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        statusText: "OK",
        headers: new Headers({ "content-type": "application/json" }),
        json: () => new Promise(() => {}),
        text: () => Promise.resolve(""),
      } as unknown as Response),
    );

    const pending = apiGet("/documents", {
      signal: externalController.signal,
      timeoutMs: 5_000,
    });
    await Promise.resolve();
    externalController.abort();

    await expect(pending).rejects.toMatchObject({
      isNetworkError: false,
      isTimeout: false,
      message: "Request was cancelled.",
    });
    expect(removeSpy).toHaveBeenCalled();
  });
});
