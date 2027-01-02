import { ApiClientError, apiPost } from "@/services/apiClient";
import type {
  DocumentCompareRequest,
  DocumentCompareResponse,
} from "@/types/comparison";

export const COMPARISON_TIMEOUT_MS = 120_000;
export const MIN_COMPARE_DOCS = 2;
export const MAX_COMPARE_DOCS = 5;
export const DEFAULT_COMPARE_TOP_K_PER_DOC = 4;
export const MAX_COMPARE_TOP_K_PER_DOC = 20;
export const MAX_COMPARE_CANDIDATE_K = 50;
export const MIN_COMPARE_TOTAL_PASSAGES = 2;
export const MAX_COMPARE_TOTAL_PASSAGES = 25;
export const DEFAULT_COMPARE_CANDIDATE_PAIRS = 20;
export const MAX_COMPARE_CANDIDATE_PAIRS = 50;
export const MAX_FOCUS_TOPIC_LENGTH = 300;

export function compareDocuments(
  payload: DocumentCompareRequest,
  options?: { signal?: AbortSignal },
): Promise<DocumentCompareResponse> {
  const requestBody: DocumentCompareRequest = {
    doc_ids: payload.doc_ids.map((id) => id.trim()),
  };

  if (payload.focus_topic !== undefined && payload.focus_topic !== null) {
    const trimmedTopic = payload.focus_topic.trim();
    if (trimmedTopic) {
      requestBody.focus_topic = trimmedTopic;
    }
  }

  if (payload.top_k_per_doc !== undefined) {
    requestBody.top_k_per_doc = payload.top_k_per_doc;
  }

  if (payload.candidate_k !== undefined && payload.candidate_k !== null) {
    requestBody.candidate_k = payload.candidate_k;
  }

  if (
    payload.max_total_passages !== undefined &&
    payload.max_total_passages !== null
  ) {
    requestBody.max_total_passages = payload.max_total_passages;
  }

  if (payload.max_candidate_pairs !== undefined) {
    requestBody.max_candidate_pairs = payload.max_candidate_pairs;
  }

  return apiPost<DocumentCompareResponse>("/documents/compare", requestBody, {
    signal: options?.signal,
    timeoutMs: COMPARISON_TIMEOUT_MS,
  });
}

export function formatComparisonError(error: unknown): string {
  if (error instanceof ApiClientError) {
    if (error.isTimeout) {
      return "Document comparison timed out. Try reducing the number of documents or passages per document.";
    }
    if (error.isNetworkError) {
      return "Unable to reach the comparison service. Check that the backend is running.";
    }
    if (error.status === 401) {
      return "Your session expired. Sign in again to compare documents.";
    }
    if (error.status === 404) {
      return (
        error.detail ||
        "One or more selected documents were not found, are inaccessible, or are not completed yet."
      );
    }
    if (error.status === 422) {
      return (
        error.detail ||
        "Invalid comparison parameters. Check document count and numeric limits."
      );
    }
    if (error.status === 502) {
      return "The language model returned an invalid comparison response. Please retry.";
    }
    if (error.status === 503) {
      return "Comparison service is temporarily busy or unavailable. Please retry shortly.";
    }
    return error.detail || error.message;
  }

  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }

  return "Failed to compare the selected documents.";
}
