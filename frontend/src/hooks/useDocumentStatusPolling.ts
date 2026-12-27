import { useEffect, useRef } from "react";
import { ApiClientError } from "@/services/apiClient";
import { getDocumentStatus } from "@/services/documentService";
import type { DocumentStatusResponse } from "@/types/document";

export const DEFAULT_POLL_INTERVAL_MS = 3_000;

export interface UseDocumentStatusPollingOptions {
  trackedDocIds: string[];
  intervalMs?: number;
  onStatusUpdate: (statuses: DocumentStatusResponse[]) => void;
  onTerminalReached: (terminalDocIds: string[]) => void;
  onDocumentNotFound?: (docId: string) => void;
}

export function useDocumentStatusPolling({
  trackedDocIds,
  intervalMs = DEFAULT_POLL_INTERVAL_MS,
  onStatusUpdate,
  onTerminalReached,
  onDocumentNotFound,
}: UseDocumentStatusPollingOptions): void {
  const onStatusUpdateRef = useRef(onStatusUpdate);
  const onTerminalReachedRef = useRef(onTerminalReached);
  const onDocumentNotFoundRef = useRef(onDocumentNotFound);

  useEffect(() => {
    onStatusUpdateRef.current = onStatusUpdate;
    onTerminalReachedRef.current = onTerminalReached;
    onDocumentNotFoundRef.current = onDocumentNotFound;
  }, [onStatusUpdate, onTerminalReached, onDocumentNotFound]);

  const sortedUniqueIds = Array.from(new Set(trackedDocIds)).sort();
  const trackedKey = sortedUniqueIds.join("|");

  useEffect(() => {
    if (!trackedKey) {
      return;
    }

    const activeIds = trackedKey.split("|");
    let cancelled = false;
    let inFlight = false;
    let timerId: number | null = null;
    let activeController: AbortController | null = null;

    const scheduleNext = () => {
      if (cancelled) {
        return;
      }
      timerId = window.setTimeout(() => {
        void pollOnce();
      }, intervalMs);
    };

    const pollOnce = async () => {
      if (cancelled || inFlight) {
        return;
      }
      inFlight = true;
      const controller = new AbortController();
      activeController = controller;

      const updated: DocumentStatusResponse[] = [];
      const terminalIds: string[] = [];

      try {
        const results = await Promise.allSettled(
          activeIds.map((docId) =>
            getDocumentStatus(docId, { signal: controller.signal }),
          ),
        );

        if (cancelled || controller.signal.aborted) {
          return;
        }

        results.forEach((result, index) => {
          const docId = activeIds[index];
          if (result.status === "fulfilled") {
            updated.push(result.value);
            if (
              result.value.status === "completed" ||
              result.value.status === "failed"
            ) {
              terminalIds.push(docId);
            }
          } else if (
            result.reason instanceof ApiClientError &&
            result.reason.status === 404
          ) {
            onDocumentNotFoundRef.current?.(docId);
          }
        });

        if (updated.length > 0) {
          onStatusUpdateRef.current(updated);
        }
        if (terminalIds.length > 0) {
          onTerminalReachedRef.current(terminalIds);
        }
      } finally {
        if (activeController === controller) {
          activeController = null;
        }
        inFlight = false;
        const remaining = activeIds.filter((id) => !terminalIds.includes(id));
        if (!cancelled && remaining.length > 0) {
          scheduleNext();
        }
      }
    };

    scheduleNext();

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      activeController?.abort();
    };
  }, [trackedKey, intervalMs]);
}
