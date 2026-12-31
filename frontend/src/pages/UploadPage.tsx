import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
  type FormEvent,
} from "react";
import {
  CheckCircle2,
  FileText,
  RefreshCw,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { AppLayout } from "@/components/layout/AppLayout";
import { useOptionalAuth } from "@/hooks/useAuth";
import {
  Badge,
  Button,
  Card,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  LoadingState,
  Pagination,
} from "@/components/ui";
import { useDocumentStatusPolling } from "@/hooks/useDocumentStatusPolling";
import {
  formatFileSize,
  validateDocIdInput,
  validatePdfFile,
} from "@/lib/pdfValidation";
import { ApiClientError } from "@/services/apiClient";
import {
  deleteDocument,
  getDocumentDetail,
  listDocuments,
  uploadDocument,
} from "@/services/documentService";
import type { DocumentStatus } from "@/types/common";
import type {
  DocumentStatusResponse,
  DocumentSummary,
  DocumentUploadResponse,
} from "@/types/document";

const PAGE_SIZE = 10;

function formatDateTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function UploadPage() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [customDocId, setCustomDocId] = useState("");
  const [customTitle, setCustomTitle] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccess, setUploadSuccess] =
    useState<DocumentUploadResponse | null>(null);

  // Document list state
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [statusFilter, setStatusFilter] = useState<DocumentStatus | "">("");
  const [isLoadingList, setIsLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  // Per-doc error messages (populated from polling or GET /documents/{doc_id})
  const [errorMessagesByDocId, setErrorMessagesByDocId] = useState<
    Record<string, string>
  >({});
  const fetchedErrorDocIdsRef = useRef<Set<string>>(new Set());

  // Recently uploaded doc IDs that should be polled even if not on the current filtered page
  const [extraTrackedDocIds, setExtraTrackedDocIds] = useState<string[]>([]);
  const auth = useOptionalAuth();
  const currentEpoch = auth?.sessionEpoch ?? 0;
  const activeEpochRef = useRef<number>(currentEpoch);
  const isMountedRef = useRef(true);

  useEffect(() => {
    activeEpochRef.current = currentEpoch;
  }, [currentEpoch]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  // Delete confirmation state
  const [deleteTarget, setDeleteTarget] = useState<DocumentSummary | null>(
    null,
  );
  const [isDeleting, setIsDeleting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);

  const fetchDocumentsList = useCallback(
    async (signal?: AbortSignal) => {
      const requestEpoch = activeEpochRef.current;
      setIsLoadingList(true);
      setListError(null);
      try {
        const res = await listDocuments({
          limit: PAGE_SIZE,
          offset,
          status: statusFilter,
          signal,
        });
        if (
          signal?.aborted ||
          !isMountedRef.current ||
          requestEpoch !== activeEpochRef.current
        ) {
          return;
        }
        setDocuments(res.items);
        setTotal(res.total);
      } catch (err) {
        if (
          signal?.aborted ||
          !isMountedRef.current ||
          requestEpoch !== activeEpochRef.current ||
          (err instanceof ApiClientError &&
            (err.message === "Request was cancelled." || err.isStaleSession))
        ) {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load indexed documents.";
        setListError(message);
      } finally {
        if (!signal?.aborted) {
          setIsLoadingList(false);
        }
      }
    },
    [offset, statusFilter],
  );

  useEffect(() => {
    const controller = new AbortController();
    void listDocuments({
      limit: PAGE_SIZE,
      offset,
      status: statusFilter,
      signal: controller.signal,
    })
      .then((res) => {
        if (controller.signal.aborted) {
          return;
        }
        setDocuments(res.items);
        setTotal(res.total);
        setListError(null);
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          (err instanceof ApiClientError &&
            err.message === "Request was cancelled.")
        ) {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load indexed documents.";
        setListError(message);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoadingList(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [offset, statusFilter]);

  // Fetch persisted error_message via GET /documents/{doc_id} for failed rows not yet populated.
  useEffect(() => {
    const failedNeedingDetails = documents.filter(
      (doc) =>
        doc.status === "failed" &&
        !errorMessagesByDocId[doc.doc_id] &&
        !fetchedErrorDocIdsRef.current.has(doc.doc_id),
    );
    if (failedNeedingDetails.length === 0) {
      return;
    }

    const controller = new AbortController();
    for (const doc of failedNeedingDetails) {
      fetchedErrorDocIdsRef.current.add(doc.doc_id);
      void getDocumentDetail(doc.doc_id, { signal: controller.signal })
        .then((detail) => {
          if (controller.signal.aborted || !detail.error_message) {
            return;
          }
          setErrorMessagesByDocId((prev) => ({
            ...prev,
            [doc.doc_id]: detail.error_message as string,
          }));
        })
        .catch(() => {
          fetchedErrorDocIdsRef.current.delete(doc.doc_id);
        });
    }

    return () => controller.abort();
  }, [documents, errorMessagesByDocId]);

  const trackedDocIds = useMemo(() => {
    const activeFromPage = documents
      .filter((d) => d.status === "pending" || d.status === "processing")
      .map((d) => d.doc_id);
    return Array.from(new Set([...activeFromPage, ...extraTrackedDocIds]));
  }, [documents, extraTrackedDocIds]);

  const handlePollingUpdates = useCallback(
    (updates: DocumentStatusResponse[]) => {
      const byId = new Map(updates.map((u) => [u.doc_id, u]));
      setDocuments((prev) =>
        prev.map((doc) => {
          const next = byId.get(doc.doc_id);
          if (!next) {
            return doc;
          }
          return {
            ...doc,
            status: next.status,
            page_count: next.page_count,
            chunk_count: next.chunk_count,
          };
        }),
      );
      setErrorMessagesByDocId((prev) => {
        const nextMap = { ...prev };
        let changed = false;
        for (const item of updates) {
          if (item.error_message) {
            nextMap[item.doc_id] = item.error_message;
            changed = true;
          } else if (item.status === "completed" && nextMap[item.doc_id]) {
            delete nextMap[item.doc_id];
            changed = true;
          }
        }
        return changed ? nextMap : prev;
      });
    },
    [],
  );

  const handleTerminalReached = useCallback(
    (terminalIds: string[]) => {
      setExtraTrackedDocIds((prev) =>
        prev.filter((id) => !terminalIds.includes(id)),
      );
      void fetchDocumentsList();
    },
    [fetchDocumentsList],
  );

  const handlePolledNotFound = useCallback((docId: string) => {
    setExtraTrackedDocIds((prev) => prev.filter((id) => id !== docId));
  }, []);

  useDocumentStatusPolling({
    trackedDocIds,
    onStatusUpdate: handlePollingUpdates,
    onTerminalReached: handleTerminalReached,
    onDocumentNotFound: handlePolledNotFound,
  });

  const handleFileCandidate = (file: File | null) => {
    setUploadSuccess(null);
    setActionError(null);
    if (!file) {
      return;
    }
    const check = validatePdfFile(file);
    if (!check.valid) {
      setSelectedFile(null);
      setUploadError(check.error ?? "Invalid PDF file.");
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      return;
    }
    setUploadError(null);
    setSelectedFile(file);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    if (isUploading) {
      return;
    }
    const file = event.dataTransfer.files?.[0] ?? null;
    handleFileCandidate(file);
  };

  const clearSelectedFile = () => {
    setSelectedFile(null);
    setUploadError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleUploadSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (isUploading) {
      return;
    }

    setUploadSuccess(null);
    setActionError(null);

    if (!selectedFile) {
      setUploadError("Please select a PDF file to upload.");
      return;
    }

    const fileCheck = validatePdfFile(selectedFile);
    if (!fileCheck.valid) {
      setUploadError(fileCheck.error ?? "Invalid PDF file.");
      return;
    }

    const docIdCheck = validateDocIdInput(customDocId);
    if (!docIdCheck.valid) {
      setUploadError(docIdCheck.error ?? "Invalid document ID.");
      return;
    }

    const requestEpoch = activeEpochRef.current;
    setIsUploading(true);
    setUploadError(null);

    try {
      const created = await uploadDocument({
        file: selectedFile,
        docId: customDocId,
        title: customTitle,
      });
      if (!isMountedRef.current || requestEpoch !== activeEpochRef.current) {
        return;
      }

      setUploadSuccess(created);
      setSelectedFile(null);
      setCustomDocId("");
      setCustomTitle("");
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      // Immediately track this new upload for background status polling
      setExtraTrackedDocIds((prev) =>
        prev.includes(created.doc_id) ? prev : [...prev, created.doc_id],
      );

      // Show returned pending document immediately if on page 1 and filter allows it
      if (
        offset === 0 &&
        (!statusFilter || statusFilter === created.status)
      ) {
        const newSummary: DocumentSummary = {
          doc_id: created.doc_id,
          title: created.title,
          filename: created.filename,
          page_count: created.page_count,
          status: created.status,
          chunk_count: 0,
          created_at: created.created_at,
        };
        setDocuments((prev) =>
          [
            newSummary,
            ...prev.filter((d) => d.doc_id !== created.doc_id),
          ].slice(0, PAGE_SIZE),
        );
        setTotal((prev) => prev + 1);
      }

      void fetchDocumentsList();
    } catch (err) {
      if (
        !isMountedRef.current ||
        requestEpoch !== activeEpochRef.current ||
        (err instanceof ApiClientError && err.isStaleSession)
      ) {
        return;
      }
      const message =
        err instanceof Error
          ? err.message
          : "Upload failed due to an unexpected error.";
      setUploadError(message);
    } finally {
      if (isMountedRef.current) {
        setIsUploading(false);
      }
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || isDeleting) {
      return;
    }
    const requestEpoch = activeEpochRef.current;
    const targetDoc = deleteTarget;
    setIsDeleting(true);
    setActionError(null);
    setActionNotice(null);

    try {
      const res = await deleteDocument(targetDoc.doc_id);
      if (!isMountedRef.current || requestEpoch !== activeEpochRef.current) {
        return;
      }
      setDeleteTarget(null);
      setExtraTrackedDocIds((prev) =>
        prev.filter((id) => id !== targetDoc.doc_id),
      );
      setActionNotice(
        `Deleted "${targetDoc.title}" (${res.chunks_deleted} chunks removed).`,
      );

      // If deleting the last item on a non-first page, step back one page cleanly.
      if (documents.length === 1 && offset > 0) {
        setOffset(Math.max(0, offset - PAGE_SIZE));
      } else {
        await fetchDocumentsList();
      }
    } catch (err) {
      setDeleteTarget(null);
      if (err instanceof ApiClientError && err.status === 409) {
        setActionError(
          `Cannot delete "${targetDoc.doc_id}" while ingestion is still processing. Wait for it to finish and try again.`,
        );
      } else {
        const message =
          err instanceof Error ? err.message : "Failed to delete document.";
        setActionError(message);
      }
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <AppLayout
      title="Documents"
      subtitle="Upload research PDFs, track ingestion status, and manage indexed chunks."
    >
      <div className="space-y-6">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-slate-900">
              Documents
            </h2>
            <p className="mt-1 text-sm text-slate-600">
              Upload research papers as PDF files to extract page-level chunks
              and index embeddings into PostgreSQL and Qdrant.
            </p>
          </div>
          {trackedDocIds.length > 0 && (
            <Badge tone="processing" dot>
              Polling {trackedDocIds.length} active{" "}
              {trackedDocIds.length === 1 ? "job" : "jobs"}
            </Badge>
          )}
        </div>

        <Card
          title="Upload Research PDF"
          description="Supports valid .pdf files up to 50 MB. Ingestion runs asynchronously after acceptance (HTTP 202)."
        >
          <form onSubmit={handleUploadSubmit} className="space-y-4">
            {uploadError && (
              <ErrorBanner
                title="Upload error"
                message={uploadError}
                onDismiss={() => setUploadError(null)}
              />
            )}

            {uploadSuccess && (
              <div
                role="status"
                className="flex items-start justify-between gap-3 rounded-lg border border-indigo-200 bg-indigo-50 px-4 py-3 text-xs text-indigo-950"
              >
                <div className="flex items-start gap-2.5">
                  <CheckCircle2
                    className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600"
                    aria-hidden="true"
                  />
                  <div>
                    <p className="font-semibold">
                      PDF accepted for background ingestion (
                      <code className="font-mono">{uploadSuccess.doc_id}</code>)
                    </p>
                    <p className="mt-0.5 text-indigo-900">
                      Initial status:{" "}
                      <span className="font-mono font-medium">
                        {uploadSuccess.status}
                      </span>{" "}
                      ({uploadSuccess.page_count}{" "}
                      {uploadSuccess.page_count === 1 ? "page" : "pages"}).{" "}
                      {uploadSuccess.message}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setUploadSuccess(null)}
                  aria-label="Dismiss upload notice"
                  className="rounded p-1 text-indigo-700 hover:bg-indigo-100"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            )}

            <div
              onDragOver={(e) => {
                e.preventDefault();
                if (!isUploading) setIsDragging(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                setIsDragging(false);
              }}
              onDrop={handleDrop}
              className={`flex flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${
                isDragging
                  ? "border-indigo-500 bg-indigo-50/70"
                  : "border-slate-300 bg-slate-50/70"
              }`}
            >
              <input
                ref={fileInputRef}
                id="pdf-file-input"
                aria-label="Select PDF file"
                type="file"
                accept=".pdf,application/pdf"
                disabled={isUploading}
                onChange={(e) =>
                  handleFileCandidate(e.target.files?.[0] ?? null)
                }
                className="sr-only"
              />

              <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-slate-200 bg-white text-indigo-600 shadow-xs">
                <UploadCloud className="h-5 w-5" aria-hidden="true" />
              </div>

              {selectedFile ? (
                <div className="flex flex-col items-center gap-2">
                  <div className="flex flex-wrap items-center justify-center gap-2 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs">
                    <FileText
                      className="h-4 w-4 text-indigo-600"
                      aria-hidden="true"
                    />
                    <span className="font-medium text-slate-900">
                      {selectedFile.name}
                    </span>
                    <span className="font-mono text-slate-500">
                      ({formatFileSize(selectedFile.size)})
                    </span>
                    <button
                      type="button"
                      onClick={clearSelectedFile}
                      disabled={isUploading}
                      aria-label="Remove selected file"
                      className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-50"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                  <p className="text-[11px] text-slate-500">
                    Ready to upload, or choose a different PDF file.
                  </p>
                </div>
              ) : (
                <>
                  <p className="text-sm font-medium text-slate-900">
                    Drag and drop a research PDF here
                  </p>
                  <p className="mt-1 text-xs text-slate-500">
                    PDF files only (`.pdf`), max 50 MB
                  </p>
                </>
              )}

              <div className="mt-4">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={isUploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {selectedFile ? "Change File" : "Choose PDF"}
                </Button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="upload-title"
                  className="block text-xs font-medium text-slate-700"
                >
                  Document Title (optional)
                </label>
                <input
                  id="upload-title"
                  type="text"
                  value={customTitle}
                  disabled={isUploading}
                  onChange={(e) => setCustomTitle(e.target.value)}
                  placeholder="Defaults to filename"
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:bg-slate-100"
                />
              </div>

              <div>
                <label
                  htmlFor="upload-doc-id"
                  className="block text-xs font-medium text-slate-700"
                >
                  Custom Document ID (optional)
                </label>
                <input
                  id="upload-doc-id"
                  type="text"
                  value={customDocId}
                  disabled={isUploading}
                  onChange={(e) => setCustomDocId(e.target.value)}
                  placeholder="Auto-generated slug (e.g., my_paper)"
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-3 py-1.5 font-mono text-sm text-slate-900 placeholder:font-sans placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:bg-slate-100"
                />
              </div>
            </div>

            <div className="flex justify-end">
              <Button
                type="submit"
                variant="primary"
                loading={isUploading}
                disabled={!selectedFile || isUploading}
                leftIcon={<UploadCloud className="h-4 w-4" />}
              >
                {isUploading ? "Uploading…" : "Upload PDF"}
              </Button>
            </div>
          </form>
        </Card>

        {actionError && (
          <ErrorBanner
            title="Action failed"
            message={actionError}
            onDismiss={() => setActionError(null)}
          />
        )}

        {actionNotice && (
          <div
            role="status"
            className="flex items-center justify-between gap-3 rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-900"
          >
            <span>{actionNotice}</span>
            <button
              type="button"
              onClick={() => setActionNotice(null)}
              aria-label="Dismiss notification"
              className="rounded p-1 text-emerald-700 hover:bg-emerald-100"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}

        <Card
          title="Indexed Documents"
          description="Documents stored in PostgreSQL and indexed for retrieval."
          noPadding
          action={
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="document-status-filter" className="sr-only">
                Filter by status
              </label>
              <select
                id="document-status-filter"
                aria-label="Filter by status"
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value as DocumentStatus | "");
                  setOffset(0);
                }}
                className="h-8 rounded-md border border-slate-300 bg-white px-2.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
              >
                <option value="">All statuses</option>
                <option value="pending">pending</option>
                <option value="processing">processing</option>
                <option value="completed">completed</option>
                <option value="failed">failed</option>
              </select>

              <Button
                variant="outline"
                size="sm"
                onClick={() => void fetchDocumentsList()}
                disabled={isLoadingList}
                leftIcon={
                  <RefreshCw
                    className={`h-3.5 w-3.5 ${isLoadingList ? "animate-spin" : ""}`}
                  />
                }
              >
                Refresh
              </Button>
            </div>
          }
        >
          {listError && (
            <div className="p-4">
              <ErrorBanner
                title="Failed to load documents"
                message={listError}
                onRetry={() => void fetchDocumentsList()}
              />
            </div>
          )}

          {isLoadingList && documents.length === 0 ? (
            <div className="p-5">
              <LoadingState
                mode="skeleton"
                rows={4}
                label="Loading documents…"
              />
            </div>
          ) : documents.length === 0 && !listError ? (
            <div className="p-5">
              <EmptyState
                icon={<FileText className="h-5 w-5" aria-hidden="true" />}
                title={
                  statusFilter
                    ? `No ${statusFilter} documents`
                    : "No documents uploaded yet"
                }
                description={
                  statusFilter
                    ? "Try clearing the status filter or uploading a new PDF above."
                    : "Upload a research paper PDF above to start indexing."
                }
              />
            </div>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                      <th className="px-5 py-3 font-medium">Document</th>
                      <th className="px-4 py-3 font-medium">Doc ID</th>
                      <th className="px-4 py-3 font-medium">Pages</th>
                      <th className="px-4 py-3 font-medium">Chunks</th>
                      <th className="px-4 py-3 font-medium">Status</th>
                      <th className="px-4 py-3 font-medium">Created</th>
                      <th className="px-5 py-3 text-right font-medium">
                        Actions
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {documents.map((doc) => {
                      const docErr = errorMessagesByDocId[doc.doc_id];
                      return (
                        <tr
                          key={doc.doc_id}
                          className="transition-colors hover:bg-slate-50/70"
                        >
                          <td className="px-5 py-3.5 align-top">
                            <div className="max-w-xs">
                              <p className="font-medium text-slate-900">
                                {doc.title}
                              </p>
                              <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                                {doc.filename}
                              </p>
                              {doc.status === "failed" && docErr && (
                                <p
                                  role="note"
                                  className="mt-1.5 rounded border border-rose-200 bg-rose-50 px-2 py-1 text-[11px] text-rose-800"
                                >
                                  {docErr}
                                </p>
                              )}
                            </div>
                          </td>
                          <td className="px-4 py-3.5 align-top font-mono text-[11px] text-slate-700">
                            {doc.doc_id}
                          </td>
                          <td className="px-4 py-3.5 align-top font-mono tabular-nums text-slate-700">
                            {doc.page_count}
                          </td>
                          <td className="px-4 py-3.5 align-top font-mono tabular-nums text-slate-700">
                            {doc.chunk_count}
                          </td>
                          <td className="px-4 py-3.5 align-top">
                            <Badge tone={doc.status} dot>
                              {doc.status}
                            </Badge>
                          </td>
                          <td className="px-4 py-3.5 align-top whitespace-nowrap text-slate-600">
                            {formatDateTime(doc.created_at)}
                          </td>
                          <td className="px-5 py-3.5 align-top text-right">
                            <Button
                              variant="outline"
                              size="sm"
                              aria-label={`Delete ${doc.doc_id}`}
                              onClick={() => setDeleteTarget(doc)}
                              leftIcon={
                                <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                              }
                            >
                              Delete
                            </Button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <Pagination
                total={total}
                limit={PAGE_SIZE}
                offset={offset}
                onPageChange={setOffset}
                disabled={isLoadingList}
              />
            </>
          )}
        </Card>
      </div>

      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete document?"
        description={
          deleteTarget
            ? `Are you sure you want to delete "${deleteTarget.title}" (${deleteTarget.doc_id})? This removes its PostgreSQL document record, ${deleteTarget.chunk_count} indexed chunks, Qdrant vector embeddings, and any managed uploaded PDF file.`
            : ""
        }
        confirmLabel="Delete document"
        confirmVariant="danger"
        loading={isDeleting}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => {
          if (!isDeleting) {
            setDeleteTarget(null);
          }
        }}
      />
    </AppLayout>
  );
}
