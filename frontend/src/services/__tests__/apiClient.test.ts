import { describe, expect, it, vi } from "vitest";
import { ApiClientError, apiGet, apiPost } from "@/services/apiClient";
import { uploadDocument } from "@/services/documentService";

describe("apiClient & documentService", () => {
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
});
