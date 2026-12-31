import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { AuthContext, type AuthContextValue } from "@/contexts/authContextValue";
import { ApiClientError } from "@/services/apiClient";
import {
  fetchCurrentUser,
  formatAuthErrorMessage,
  loginUser,
  registerUser,
} from "@/services/authService";
import {
  clearAccessToken,
  getAccessToken,
  getAuthEpoch,
  setAccessToken,
  setUnauthorizedHandler,
} from "@/services/authTokenStore";
import type {
  AuthLoginRequest,
  AuthRegisterRequest,
  AuthStatus,
  UserPublic,
} from "@/types/auth";

export interface AuthProviderProps {
  children: ReactNode;
  initialToken?: string | null;
}

export function AuthProvider({ children, initialToken }: AuthProviderProps) {
  const [sessionEpoch, setSessionEpoch] = useState<number>(() => {
    if (typeof initialToken === "string" && initialToken.trim()) {
      return setAccessToken(initialToken);
    }
    if (initialToken === null) {
      return clearAccessToken();
    }
    return getAuthEpoch();
  });
  const [user, setUser] = useState<UserPublic | null>(null);
  const [status, setStatus] = useState<AuthStatus>(() =>
    getAccessToken() ? "initializing" : "unauthenticated",
  );
  const [suppressReturnRedirect, setSuppressReturnRedirect] = useState(false);
  const [sessionExpiredNotice, setSessionExpiredNotice] = useState<string | null>(
    null,
  );
  const [initializationError, setInitializationError] = useState<string | null>(
    null,
  );

  const sessionEpochRef = useRef<number>(sessionEpoch);
  const activeAuthOpRef = useRef<number>(0);
  const initAbortControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    sessionEpochRef.current = sessionEpoch;
  }, [sessionEpoch]);

  const applyClearSession = useCallback(
    (notice: string | null, suppressRedirect = false) => {
      initAbortControllerRef.current?.abort();
      initAbortControllerRef.current = null;
      activeAuthOpRef.current += 1;
      const nextEpoch = clearAccessToken();
      sessionEpochRef.current = nextEpoch;
      setSessionEpoch(nextEpoch);
      setUser(null);
      setStatus("unauthenticated");
      setSuppressReturnRedirect(suppressRedirect);
      setInitializationError(null);
      setSessionExpiredNotice(notice);
    },
    [],
  );

  const verifyInitialization = useCallback(
    async (controller: AbortController, capturedEpoch: number, opId: number) => {
      try {
        const verifiedUser = await fetchCurrentUser({
          signal: controller.signal,
        });
        if (
          controller.signal.aborted ||
          capturedEpoch !== sessionEpochRef.current ||
          opId !== activeAuthOpRef.current
        ) {
          return;
        }
        setUser(verifiedUser);
        setStatus("authenticated");
        setInitializationError(null);
        setSessionExpiredNotice(null);
      } catch (err: unknown) {
        if (
          controller.signal.aborted ||
          capturedEpoch !== sessionEpochRef.current ||
          opId !== activeAuthOpRef.current
        ) {
          return;
        }
        if (err instanceof ApiClientError) {
          if (err.isStaleSession || err.message === "Request was cancelled.") {
            return;
          }
          if (err.status === 401) {
            applyClearSession(
              "Your session expired or is invalid. Please sign in again.",
            );
            return;
          }
        }
        // Preserve the in-memory token for temporary network/timeout/5xx failures.
        setUser(null);
        setStatus("initialization_error");
        setInitializationError(formatAuthErrorMessage(err, "session"));
      } finally {
        if (initAbortControllerRef.current === controller) {
          initAbortControllerRef.current = null;
        }
      }
    },
    [applyClearSession],
  );

  useEffect(() => {
    setUnauthorizedHandler((failedEpoch) => {
      if (failedEpoch !== sessionEpochRef.current) {
        return;
      }
      applyClearSession(
        "Your session expired or is invalid. Please sign in again.",
      );
    });
    return () => {
      setUnauthorizedHandler(null);
    };
  }, [applyClearSession]);

  useEffect(() => {
    const token = getAccessToken();
    if (!token) {
      return;
    }

    initAbortControllerRef.current?.abort();
    const controller = new AbortController();
    initAbortControllerRef.current = controller;
    const capturedEpoch = sessionEpochRef.current;
    const opId = ++activeAuthOpRef.current;

    void verifyInitialization(controller, capturedEpoch, opId);

    return () => {
      controller.abort();
      if (initAbortControllerRef.current === controller) {
        initAbortControllerRef.current = null;
      }
    };
  }, [verifyInitialization]);

  const retryInitialization = useCallback(async (): Promise<void> => {
    const token = getAccessToken();
    if (!token) {
      applyClearSession(null);
      return;
    }

    initAbortControllerRef.current?.abort();
    const controller = new AbortController();
    initAbortControllerRef.current = controller;
    const capturedEpoch = sessionEpochRef.current;
    const opId = ++activeAuthOpRef.current;

    setStatus("initializing");
    setInitializationError(null);
    await verifyInitialization(controller, capturedEpoch, opId);
  }, [applyClearSession, verifyInitialization]);

  const login = useCallback(async (payload: AuthLoginRequest): Promise<UserPublic> => {
    initAbortControllerRef.current?.abort();
    initAbortControllerRef.current = null;
    const opId = ++activeAuthOpRef.current;
    const res = await loginUser(payload);
    if (opId !== activeAuthOpRef.current) {
      throw new ApiClientError("Authentication operation was superseded.");
    }
    const nextEpoch = setAccessToken(res.access_token);
    sessionEpochRef.current = nextEpoch;
    setSessionEpoch(nextEpoch);
    setSuppressReturnRedirect(false);
    setInitializationError(null);
    setUser(res.user);
    setStatus("authenticated");
    setSessionExpiredNotice(null);
    return res.user;
  }, []);

  const register = useCallback(
    async (payload: AuthRegisterRequest): Promise<UserPublic> => {
      initAbortControllerRef.current?.abort();
      initAbortControllerRef.current = null;
      const opId = ++activeAuthOpRef.current;
      const res = await registerUser(payload);
      if (opId !== activeAuthOpRef.current) {
        throw new ApiClientError("Authentication operation was superseded.");
      }
      const nextEpoch = setAccessToken(res.access_token);
      sessionEpochRef.current = nextEpoch;
      setSessionEpoch(nextEpoch);
      setSuppressReturnRedirect(false);
      setInitializationError(null);
      setUser(res.user);
      setStatus("authenticated");
      setSessionExpiredNotice(null);
      return res.user;
    },
    [],
  );

  const logout = useCallback(() => {
    applyClearSession(null, true);
  }, [applyClearSession]);

  const refreshUser = useCallback(async (): Promise<UserPublic | null> => {
    const token = getAccessToken();
    if (!token) {
      applyClearSession(null);
      return null;
    }
    const capturedEpoch = sessionEpochRef.current;
    try {
      const verified = await fetchCurrentUser();
      if (capturedEpoch !== sessionEpochRef.current) {
        return null;
      }
      setUser(verified);
      setStatus("authenticated");
      return verified;
    } catch (err) {
      if (
        capturedEpoch === sessionEpochRef.current &&
        err instanceof ApiClientError &&
        err.status === 401
      ) {
        applyClearSession(
          "Your session expired or is invalid. Please sign in again.",
        );
        return null;
      }
      throw err;
    }
  }, [applyClearSession]);

  const clearSessionExpiredNotice = useCallback(() => {
    setSessionExpiredNotice(null);
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      status,
      isAuthenticated: status === "authenticated" && user !== null,
      isLoading: status === "initializing",
      sessionEpoch,
      suppressReturnRedirect,
      sessionExpiredNotice,
      initializationError,
      clearSessionExpiredNotice,
      login,
      register,
      logout,
      refreshUser,
      retryInitialization,
    }),
    [
      user,
      status,
      sessionEpoch,
      suppressReturnRedirect,
      sessionExpiredNotice,
      initializationError,
      clearSessionExpiredNotice,
      login,
      register,
      logout,
      refreshUser,
      retryInitialization,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
