import { API_BASE_URL } from "@/services/config";
import type { ApiErrorPayload } from "@/types/document";

const DEFAULT_TIMEOUT_MS = 15_000;

export type QueryValue = string | number | boolean | null | undefined;

export interface ApiRequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  query?: Record<string, QueryValue>;
  body?: unknown;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  timeoutMs?: number;
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly isNetworkError: boolean;
  readonly isTimeout: boolean;

  constructor(
    message: string,
    options: {
      status?: number;
      detail?: string;
      isNetworkError?: boolean;
      isTimeout?: boolean;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status ?? 0;
    this.detail = options.detail ?? message;
    this.isNetworkError = Boolean(options.isNetworkError);
    this.isTimeout = Boolean(options.isTimeout);
  }
}

function buildUrl(path: string, query?: Record<string, QueryValue>): string {
  const base = API_BASE_URL.replace(/\/+$/, "");
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const fullPath = `${base}${normalizedPath}`;

  if (!query) {
    return fullPath;
  }

  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") {
      params.set(key, String(value));
    }
  }
  const qs = params.toString();
  return qs ? `${fullPath}?${qs}` : fullPath;
}

function extractReadableError(
  payload: unknown,
  status: number,
  statusText: string,
): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as ApiErrorPayload).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail.trim();
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0];
      if (
        first &&
        typeof first === "object" &&
        "msg" in first &&
        typeof (first as { msg?: unknown }).msg === "string"
      ) {
        return (first as { msg: string }).msg;
      }
    }
  }
  if (typeof payload === "string" && payload.trim()) {
    return payload.trim();
  }
  if (status === 413) {
    return "Uploaded file exceeds the backend size limit.";
  }
  if (status === 503) {
    return "Backend service is temporarily unavailable. Check database or storage health.";
  }
  return statusText ? `Request failed (${status} ${statusText}).` : `Request failed (${status}).`;
}

export async function apiRequest<T>(
  path: string,
  options: ApiRequestOptions = {},
): Promise<T> {
  const {
    method = "GET",
    query,
    body,
    headers = {},
    signal,
    timeoutMs = DEFAULT_TIMEOUT_MS,
  } = options;

  const url = buildUrl(path, query);
  const timeoutController = new AbortController();
  let timedOut = false;

  const timeoutId = window.setTimeout(() => {
    timedOut = true;
    timeoutController.abort();
  }, timeoutMs);

  const onExternalAbort = () => {
    timeoutController.abort();
  };

  if (signal) {
    if (signal.aborted) {
      window.clearTimeout(timeoutId);
      throw new ApiClientError("Request was cancelled.", {
        isNetworkError: false,
        isTimeout: false,
      });
    }
    signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  const requestHeaders: Record<string, string> = { ...headers };
  let requestBody: BodyInit | undefined;

  if (body instanceof FormData) {
    // Never manually set Content-Type for FormData so the browser sets the multipart boundary.
    requestBody = body;
  } else if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    requestBody = JSON.stringify(body);
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers: requestHeaders,
      body: requestBody,
      signal: timeoutController.signal,
    });
  } catch (err) {
    window.clearTimeout(timeoutId);
    signal?.removeEventListener("abort", onExternalAbort);

    if (timedOut) {
      throw new ApiClientError("Request timed out while waiting for the backend.", {
        isNetworkError: true,
        isTimeout: true,
      });
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Request was cancelled.");
    }
    throw new ApiClientError(
      "Unable to connect to the RetrieveIQ backend. Verify the server is running.",
      { isNetworkError: true },
    );
  }

  window.clearTimeout(timeoutId);
  signal?.removeEventListener("abort", onExternalAbort);

  const contentType = response.headers.get("content-type") || "";
  let parsedBody: unknown = null;
  try {
    if (contentType.includes("application/json")) {
      parsedBody = await response.json();
    } else {
      const text = await response.text();
      if (text) {
        try {
          parsedBody = JSON.parse(text);
        } catch {
          parsedBody = text;
        }
      }
    }
  } catch {
    parsedBody = null;
  }

  if (!response.ok) {
    const detail = extractReadableError(
      parsedBody,
      response.status,
      response.statusText,
    );
    throw new ApiClientError(detail, {
      status: response.status,
      detail,
    });
  }

  return parsedBody as T;
}

export function apiGet<T>(
  path: string,
  options: Omit<ApiRequestOptions, "method" | "body"> = {},
): Promise<T> {
  return apiRequest<T>(path, { ...options, method: "GET" });
}

export function apiPost<T>(
  path: string,
  body?: unknown,
  options: Omit<ApiRequestOptions, "method" | "body"> = {},
): Promise<T> {
  return apiRequest<T>(path, { ...options, method: "POST", body });
}

export function apiDelete<T>(
  path: string,
  options: Omit<ApiRequestOptions, "method" | "body"> = {},
): Promise<T> {
  return apiRequest<T>(path, { ...options, method: "DELETE" });
}
