import {
  getAccessToken,
  getAuthEpoch,
  notifyUnauthorized,
} from "@/services/authTokenStore";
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
  skipAuth?: boolean;
  skipSessionGuard?: boolean;
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly isNetworkError: boolean;
  readonly isTimeout: boolean;
  readonly isStaleSession: boolean;

  constructor(
    message: string,
    options: {
      status?: number;
      detail?: string;
      isNetworkError?: boolean;
      isTimeout?: boolean;
      isStaleSession?: boolean;
    } = {},
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = options.status ?? 0;
    this.detail = options.detail ?? message;
    this.isNetworkError = Boolean(options.isNetworkError);
    this.isTimeout = Boolean(options.isTimeout);
    this.isStaleSession = Boolean(options.isStaleSession);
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
  if (status === 503) {
    return "Backend service is temporarily unavailable. Check database or storage health.";
  }
  if (status >= 500) {
    return "An unexpected server error occurred. Please try again later.";
  }
  if (status === 413) {
    return "Uploaded file exceeds the backend size limit.";
  }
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
  return statusText ? `Request failed (${status} ${statusText}).` : `Request failed (${status}).`;
}

async function parseResponseBody(
  response: Response,
  signal: AbortSignal,
): Promise<unknown> {
  const contentType = response.headers.get("content-type") || "";
  const readRawBody = async (): Promise<unknown> => {
    if (contentType.includes("application/json")) {
      try {
        return await response.json();
      } catch (err) {
        if (signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
          throw err;
        }
        return null;
      }
    }
    const text = await response.text();
    if (!text) {
      return null;
    }
    try {
      return JSON.parse(text);
    } catch {
      return text;
    }
  };

  if (signal.aborted) {
    throw new DOMException("The operation was aborted.", "AbortError");
  }

  return new Promise<unknown>((resolve, reject) => {
    const onAbort = () => {
      reject(new DOMException("The operation was aborted.", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    readRawBody().then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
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
    skipAuth = false,
    skipSessionGuard = false,
  } = options;

  const requestEpoch = getAuthEpoch();
  const requestToken = skipAuth ? null : getAccessToken();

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
  if (
    requestToken &&
    !("Authorization" in requestHeaders) &&
    !("authorization" in requestHeaders)
  ) {
    requestHeaders["Authorization"] = `Bearer ${requestToken}`;
  }
  let requestBody: BodyInit | undefined;

  if (body instanceof FormData) {
    // Never manually set Content-Type for FormData so the browser sets the multipart boundary.
    requestBody = body;
  } else if (body !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    requestBody = JSON.stringify(body);
  }

  let response: Response;
  let parsedBody: unknown = null;
  try {
    response = await fetch(url, {
      method,
      headers: requestHeaders,
      body: requestBody,
      signal: timeoutController.signal,
    });

    if (!skipSessionGuard && requestToken && getAuthEpoch() !== requestEpoch) {
      throw new ApiClientError(
        "Authentication session changed while request was in progress.",
        { isStaleSession: true },
      );
    }

    parsedBody = await parseResponseBody(response, timeoutController.signal);
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (timedOut) {
      throw new ApiClientError("Request timed out while waiting for the backend.", {
        isNetworkError: true,
        isTimeout: true,
      });
    }
    if (
      signal?.aborted ||
      (err instanceof DOMException && err.name === "AbortError")
    ) {
      throw new ApiClientError("Request was cancelled.");
    }
    throw new ApiClientError(
      "Unable to connect to the RetrieveIQ backend. Verify the server is running.",
      { isNetworkError: true },
    );
  } finally {
    window.clearTimeout(timeoutId);
    signal?.removeEventListener("abort", onExternalAbort);
  }

  if (!skipSessionGuard && requestToken && getAuthEpoch() !== requestEpoch) {
    throw new ApiClientError("Authentication session changed while request was in progress.", {
      isStaleSession: true,
    });
  }

  if (!response.ok) {
    if (response.status === 401 && !skipAuth) {
      notifyUnauthorized(requestEpoch);
    }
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
