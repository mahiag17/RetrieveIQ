import { apiGet } from "@/services/apiClient";
import type { HealthResponse } from "@/types/document";

export function checkHealth(options?: {
  signal?: AbortSignal;
  timeoutMs?: number;
}): Promise<HealthResponse> {
  return apiGet<HealthResponse>("/health", {
    signal: options?.signal,
    timeoutMs: options?.timeoutMs ?? 5_000,
  });
}
