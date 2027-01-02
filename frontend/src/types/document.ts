import type { DocumentStatus } from "@/types/common";

export interface ApiErrorPayload {
  detail?: unknown;
}

export interface HealthResponse {
  status: string;
}

export interface DocumentUploadResponse {
  doc_id: string;
  title: string;
  filename: string;
  page_count: number;
  status: DocumentStatus;
  is_shared?: boolean;
  message: string;
  created_at: string;
}

export interface DocumentSummary {
  doc_id: string;
  title: string;
  filename: string;
  page_count: number;
  status: DocumentStatus;
  is_shared?: boolean;
  chunk_count: number;
  created_at: string;
}

export interface DocumentListResponse {
  items: DocumentSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentDetailResponse {
  doc_id: string;
  title: string;
  filename: string;
  file_path?: string;
  page_count: number;
  status: DocumentStatus;
  is_shared?: boolean;
  chunk_count: number;
  error_message: string | null;
  created_at: string;
}

export interface DocumentStatusResponse {
  doc_id: string;
  status: DocumentStatus;
  is_shared?: boolean;
  page_count: number;
  chunk_count: number;
  error_message: string | null;
  created_at: string;
}

export interface DocumentDeleteResponse {
  doc_id: string;
  deleted: boolean;
  chunks_deleted: number;
  vectors_deleted: boolean;
  file_deleted: boolean;
}
