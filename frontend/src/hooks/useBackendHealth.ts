import { useCallback, useEffect, useRef, useState } from "react";
import { checkHealth } from "@/services/healthService";

export type BackendHealthStatus = "checking" | "connected" | "disconnected";

export interface UseBackendHealthOptions {
  pollIntervalMs?: number;
}

export function useBackendHealth({
  pollIntervalMs = 30_000,
}: UseBackendHealthOptions = {}) {
  const [status, setStatus] = useState<BackendHealthStatus>("checking");
  const inFlightRef = useRef(false);
  const activeControllerRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);

  const runCheck = useCallback(async () => {
    if (inFlightRef.current) {
      return;
    }
    inFlightRef.current = true;
    const controller = new AbortController();
    activeControllerRef.current = controller;

    try {
      const data = await checkHealth({ signal: controller.signal });
      if (!mountedRef.current || controller.signal.aborted) {
        return;
      }
      setStatus(data.status === "ok" ? "connected" : "disconnected");
    } catch {
      if (!mountedRef.current || controller.signal.aborted) {
        return;
      }
      setStatus("disconnected");
    } finally {
      if (activeControllerRef.current === controller) {
        activeControllerRef.current = null;
      }
      inFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    const initialController = new AbortController();
    activeControllerRef.current = initialController;
    inFlightRef.current = true;

    void checkHealth({ signal: initialController.signal })
      .then((data) => {
        if (!mountedRef.current || initialController.signal.aborted) {
          return;
        }
        setStatus(data.status === "ok" ? "connected" : "disconnected");
      })
      .catch(() => {
        if (!mountedRef.current || initialController.signal.aborted) {
          return;
        }
        setStatus("disconnected");
      })
      .finally(() => {
        if (activeControllerRef.current === initialController) {
          activeControllerRef.current = null;
        }
        inFlightRef.current = false;
      });

    const intervalId = window.setInterval(() => {
      if (
        typeof document !== "undefined" &&
        document.visibilityState === "hidden"
      ) {
        return;
      }
      void runCheck();
    }, pollIntervalMs);

    return () => {
      mountedRef.current = false;
      window.clearInterval(intervalId);
      activeControllerRef.current?.abort();
    };
  }, [pollIntervalMs, runCheck]);

  return { status, refresh: runCheck };
}
