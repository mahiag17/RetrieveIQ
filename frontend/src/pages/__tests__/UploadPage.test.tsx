import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { UploadPage } from "@/pages/UploadPage";
import { ApiClientError } from "@/services/apiClient";
import * as documentService from "@/services/documentService";
import * as healthService from "@/services/healthService";
import type { DocumentSummary } from "@/types/document";

function renderUploadPage() {
  return render(
    <MemoryRouter initialEntries={["/documents"]}>
      <UploadPage />
    </MemoryRouter>,
  );
}

const SAMPLE_DOCS: DocumentSummary[] = [
  {
    doc_id: "attention_is_all_you_need",
    title: "Attention Is All You Need",
    filename: "attention.pdf",
    page_count: 15,
    status: "completed",
    chunk_count: 120,
    created_at: "2026-12-24T08:00:00Z",
  },
  {
    doc_id: "pending_paper",
    title: "Pending Paper",
    filename: "pending.pdf",
    page_count: 8,
    status: "pending",
    chunk_count: 0,
    created_at: "2026-12-27T08:00:00Z",
  },
  {
    doc_id: "processing_paper",
    title: "Processing Paper",
    filename: "processing.pdf",
    page_count: 10,
    status: "processing",
    chunk_count: 0,
    created_at: "2026-12-27T08:01:00Z",
  },
  {
    doc_id: "failed_paper",
    title: "Failed Paper",
    filename: "failed.pdf",
    page_count: 4,
    status: "failed",
    chunk_count: 0,
    created_at: "2026-12-27T08:02:00Z",
  },
];

describe("UploadPage", () => {
  beforeEach(() => {
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
    vi.spyOn(documentService, "getDocumentStatus").mockResolvedValue({
      doc_id: "pending_paper",
      status: "pending",
      page_count: 8,
      chunk_count: 0,
      error_message: null,
      created_at: "2026-12-27T08:00:00Z",
    });
    vi.spyOn(documentService, "getDocumentDetail").mockResolvedValue({
      doc_id: "failed_paper",
      title: "Failed Paper",
      filename: "failed.pdf",
      file_path: "backend/data/uploads/failed_paper.pdf",
      page_count: 4,
      status: "failed",
      chunk_count: 0,
      error_message: "Failed during Qdrant upsert.",
      created_at: "2026-12-27T08:02:00Z",
    });
  });

  it("renders document list, semantic status badges, and failed error details", async () => {
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: SAMPLE_DOCS,
      total: 4,
      limit: 10,
      offset: 0,
    });

    renderUploadPage();

    expect(await screen.findByText("Attention Is All You Need")).toBeInTheDocument();
    expect(screen.getByText("attention_is_all_you_need")).toBeInTheDocument();
    expect(screen.getByText("120")).toBeInTheDocument();
    expect(screen.getByText("completed", { selector: "span" })).toBeInTheDocument();
    expect(screen.getByText("pending", { selector: "span" })).toBeInTheDocument();
    expect(screen.getByText("processing", { selector: "span" })).toBeInTheDocument();
    expect(screen.getByText("failed", { selector: "span" })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("Failed during Qdrant upsert.")).toBeInTheDocument();
    });
  });

  it("rejects invalid and oversized files before calling upload API", async () => {
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: [],
      total: 0,
      limit: 10,
      offset: 0,
    });
    const uploadSpy = vi.spyOn(documentService, "uploadDocument");

    renderUploadPage();
    await screen.findByText("No documents uploaded yet");

    const fileInput = screen.getByLabelText("Select PDF file") as HTMLInputElement;

    const badExt = new File(["abc"], "notes.txt", { type: "application/pdf" });
    fireEvent.change(fileInput, { target: { files: [badExt] } });
    expect(await screen.findByText(/only pdf files/i)).toBeInTheDocument();

    const oversized = new File(["x"], "huge.pdf", { type: "application/pdf" });
    Object.defineProperty(oversized, "size", { value: 51 * 1024 * 1024 });
    fireEvent.change(fileInput, { target: { files: [oversized] } });
    expect(await screen.findByText(/maximum allowed size/i)).toBeInTheDocument();

    expect(uploadSpy).not.toHaveBeenCalled();
  });

  it("uploads a valid PDF, shows 202 queued notice, and handles upload errors", async () => {
    const user = userEvent.setup();
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: [],
      total: 0,
      limit: 10,
      offset: 0,
    });
    const uploadSpy = vi
      .spyOn(documentService, "uploadDocument")
      .mockResolvedValueOnce({
        doc_id: "new_paper",
        title: "New Paper",
        filename: "new_paper.pdf",
        page_count: 6,
        status: "pending",
        message: "PDF accepted and queued for background ingestion.",
        created_at: "2026-12-27T09:00:00Z",
      })
      .mockRejectedValueOnce(
        new ApiClientError("Document with doc_id 'new_paper' already exists.", {
          status: 409,
        }),
      );

    renderUploadPage();
    await screen.findByText("No documents uploaded yet");

    const fileInput = screen.getByLabelText("Select PDF file");
    const validFile = new File(["%PDF-1.7 body"], "new_paper.pdf", {
      type: "application/pdf",
    });

    await user.upload(fileInput, validFile);
    expect(screen.getByText("new_paper.pdf")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /upload pdf/i }));

    expect(
      await screen.findByText(/pdf accepted for background ingestion/i),
    ).toBeInTheDocument();
    expect(uploadSpy).toHaveBeenCalledTimes(1);

    // Second upload triggering backend 409 displays error cleanly
    await user.upload(fileInput, validFile);
    await user.click(screen.getByRole("button", { name: /upload pdf/i }));
    expect(
      await screen.findByText("Document with doc_id 'new_paper' already exists."),
    ).toBeInTheDocument();
  });

  it("supports document list pagination and status filtering", async () => {
    const user = userEvent.setup();
    const listSpy = vi
      .spyOn(documentService, "listDocuments")
      .mockResolvedValueOnce({
        items: [SAMPLE_DOCS[0]],
        total: 12,
        limit: 10,
        offset: 0,
      })
      .mockResolvedValueOnce({
        items: [SAMPLE_DOCS[3]],
        total: 12,
        limit: 10,
        offset: 10,
      })
      .mockResolvedValueOnce({
        items: [SAMPLE_DOCS[3]],
        total: 1,
        limit: 10,
        offset: 0,
      });

    renderUploadPage();
    await screen.findByText("Attention Is All You Need");

    await user.click(screen.getByRole("button", { name: /next/i }));
    await waitFor(() => {
      expect(listSpy).toHaveBeenCalledWith(
        expect.objectContaining({ limit: 10, offset: 10 }),
      );
    });

    await user.selectOptions(
      screen.getByLabelText("Filter by status"),
      "failed",
    );
    await waitFor(() => {
      expect(listSpy).toHaveBeenCalledWith(
        expect.objectContaining({ limit: 10, offset: 0, status: "failed" }),
      );
    });
  });

  it("polls pending documents until completed and cleans up timers on unmount", async () => {
    vi.useFakeTimers();
    try {
      const listSpy = vi
        .spyOn(documentService, "listDocuments")
        .mockResolvedValueOnce({
          items: [SAMPLE_DOCS[1]], // pending_paper
          total: 1,
          limit: 10,
          offset: 0,
        })
        .mockResolvedValueOnce({
          items: [
            {
              ...SAMPLE_DOCS[1],
              status: "completed",
              chunk_count: 24,
            },
          ],
          total: 1,
          limit: 10,
          offset: 0,
        });

      const statusSpy = vi
        .spyOn(documentService, "getDocumentStatus")
        .mockResolvedValueOnce({
          doc_id: "pending_paper",
          status: "processing",
          page_count: 8,
          chunk_count: 0,
          error_message: null,
          created_at: "2026-12-27T08:00:00Z",
        })
        .mockResolvedValueOnce({
          doc_id: "pending_paper",
          status: "completed",
          page_count: 8,
          chunk_count: 24,
          error_message: null,
          created_at: "2026-12-27T08:00:00Z",
        });

      const { unmount } = renderUploadPage();

      // Flush initial mount fetches
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10);
      });
      expect(screen.getByText("Pending Paper")).toBeInTheDocument();

      // First poll tick (3s): pending -> processing
      await act(async () => {
        await vi.advanceTimersByTimeAsync(3_000);
      });
      expect(statusSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByText("processing", { selector: "span" })).toBeInTheDocument();

      // Second poll tick (3s): processing -> completed, refreshes list & stops polling
      await act(async () => {
        await vi.advanceTimersByTimeAsync(3_000);
      });
      expect(statusSpy).toHaveBeenCalledTimes(2);
      expect(listSpy).toHaveBeenCalledTimes(2);
      expect(screen.getByText("completed", { selector: "span" })).toBeInTheDocument();

      // Advancing further timers does NOT poll completed documents
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000);
      });
      expect(statusSpy).toHaveBeenCalledTimes(2);

      // Verify unmount cleans up cleanly even with active timers
      unmount();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000);
      });
      expect(statusSpy).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops polling and cleans up interval immediately when unmounted mid-polling", async () => {
    vi.useFakeTimers();
    try {
      vi.spyOn(documentService, "listDocuments").mockResolvedValue({
        items: [SAMPLE_DOCS[1]], // pending_paper
        total: 1,
        limit: 10,
        offset: 0,
      });
      const statusSpy = vi
        .spyOn(documentService, "getDocumentStatus")
        .mockResolvedValue({
          doc_id: "pending_paper",
          status: "processing",
          page_count: 8,
          chunk_count: 0,
          error_message: null,
          created_at: "2026-12-27T08:00:00Z",
        });

      const { unmount } = renderUploadPage();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10);
      });

      unmount();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15_000);
      });
      expect(statusSpy).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("confirms and executes document deletion and handles 409 conflicts", async () => {
    const user = userEvent.setup();
    vi.spyOn(documentService, "listDocuments")
      .mockResolvedValueOnce({
        items: [SAMPLE_DOCS[0], SAMPLE_DOCS[2]],
        total: 2,
        limit: 10,
        offset: 0,
      })
      .mockResolvedValueOnce({
        items: [SAMPLE_DOCS[2]],
        total: 1,
        limit: 10,
        offset: 0,
      });

    const deleteSpy = vi
      .spyOn(documentService, "deleteDocument")
      .mockResolvedValueOnce({
        doc_id: "attention_is_all_you_need",
        deleted: true,
        chunks_deleted: 120,
        vectors_deleted: true,
        file_deleted: true,
      })
      .mockRejectedValueOnce(
        new ApiClientError("Document is currently processing.", { status: 409 }),
      );

    renderUploadPage();
    await screen.findByText("Attention Is All You Need");

    // Delete completed document through ConfirmDialog
    await user.click(
      screen.getByRole("button", { name: "Delete attention_is_all_you_need" }),
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText(/120 indexed chunks/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Delete document" }));

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith("attention_is_all_you_need");
    });
    expect(
      await screen.findByText(/deleted "Attention Is All You Need"/i),
    ).toBeInTheDocument();

    // Attempt deleting processing document -> 409 conflict message shown cleanly
    await user.click(
      screen.getByRole("button", { name: "Delete processing_paper" }),
    );
    await user.click(screen.getByRole("button", { name: "Delete document" }));

    expect(
      await screen.findByText(/while ingestion is still processing/i),
    ).toBeInTheDocument();
  });
});
