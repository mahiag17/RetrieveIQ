/**
 * Memory-only access token and session-epoch store.
 *
 * Security invariants:
 * - Access tokens live strictly in module memory (never localStorage, sessionStorage,
 *   cookies, IndexedDB, window properties, or URLs).
 * - Reloading or closing the tab clears the token immediately.
 * - Incrementing ``authEpoch`` on every token write or clear prevents stale
 *   in-flight responses or 401 callbacks from mutating a newer user's session.
 */

let inMemoryAccessToken: string | null = null;
let authEpoch = 0;
let unauthorizedHandler: ((failedEpoch: number) => void) | null = null;

export function getAccessToken(): string | null {
  return inMemoryAccessToken;
}

export function getAuthEpoch(): number {
  return authEpoch;
}

export function setAccessToken(token: string | null): number {
  const normalized =
    typeof token === "string" && token.trim() ? token.trim() : null;
  inMemoryAccessToken = normalized;
  authEpoch += 1;
  return authEpoch;
}

export function clearAccessToken(): number {
  inMemoryAccessToken = null;
  authEpoch += 1;
  return authEpoch;
}

export function setUnauthorizedHandler(
  handler: ((failedEpoch: number) => void) | null,
): void {
  unauthorizedHandler = handler;
}

export function notifyUnauthorized(failedEpoch: number): void {
  if (failedEpoch !== authEpoch) {
    return;
  }
  unauthorizedHandler?.(failedEpoch);
}
