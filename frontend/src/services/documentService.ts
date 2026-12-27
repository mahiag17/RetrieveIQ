import { apiDelete, apiGet, apiPost } from "@/services/apiClient";
import type { DocumentStatus } from "@/types/common";
import type {
  DocumentDeleteResponse,
  DocumentDetailResponse,
  DocumentListResponse,
  DocumentStatusResponse,
  DocumentUploadResponse,
} from "@/types/document";

export interface UploadDocumentParams {
  file: File;
  docId?: string;
  title?: string;
  signal?: AbortSignal;
}

export interface ListDocumentsParams {
  limit?: number;
  offset?: number;
  status?: DocumentStatus | "";
  signal?: AbortSignal;
}

export function uploadDocument({
  file,
  docId,
  title,
  signal,
}: UploadDocumentParams): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const trimmedDocId = docId?.trim();
  if (trimmedDocId) {
    formData.append("doc_id", trimmedDocId);
  }

  const trimmedTitle = title?.trim();
  if (trimmedTitle) {
    formData.append("title", trimmedTitle);
  }

  return apiPost<DocumentUploadResponse>("/documents", formData, {
    signal,
    timeoutMs: 60_000,
  });
}

export function listDocuments({
  limit = 20,
  offset = 0,
  status,
  signal,
}: ListDocumentsParams = {}): Promise<DocumentListResponse> {
  return apiGet<DocumentListResponse>("/documents", {
    query: {
      limit,
      offset,
      status: status || undefined,
    },
    signal,
  });
}

export function getDocumentDetail(
  docId: string,
  options?: { signal?: AbortSignal },
): Promise<DocumentDetailResponse> {
  return apiGet<DocumentDetailResponse>(
    `/documents/${encodeURIComponent(docId)}`,
    { signal: options?.signal },
  );
}

export function getDocumentStatus(
  docId: string,
  options?: { signal?: AbortSignal },
): Promise<DocumentStatusResponse> {
  return apiGet<DocumentStatusResponse>(
    `/documents/${encodeURIComponent(docId)}/status`,
    { signal: options?.signal },
  );
}

export function deleteDocument(
  docId: string,
  options?: { signal?: AbortSignal },
): Promise<DocumentDeleteResponse> {
  return apiDelete<DocumentDeleteResponse>(
    `/documents/${encodeURIComponent(docId)}`,
    { signal: options?.signal },
  );
}
