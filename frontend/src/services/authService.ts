import { ApiClientError, apiGet, apiPost } from "@/services/apiClient";
import type {
  AuthLoginRequest,
  AuthRegisterRequest,
  AuthTokenResponse,
  UserPublic,
} from "@/types/auth";

export const MIN_PASSWORD_LENGTH = 8;
export const MAX_PASSWORD_LENGTH = 128;
const MAX_EMAIL_LENGTH = 320;
const EMAIL_RE = /^[^@\s<>()[\],;:"']+@[^@\s<>()[\],;:"']+\.[^@\s<>()[\],;:"']+$/;

export function validateEmailInput(rawEmail: string): string | null {
  const normalized = rawEmail.trim().toLowerCase();
  if (!normalized) {
    return "Email address is required.";
  }
  if (
    normalized.length > MAX_EMAIL_LENGTH ||
    !EMAIL_RE.test(normalized) ||
    normalized.includes("..")
  ) {
    return "Enter a valid email address.";
  }
  const [local, domain] = normalized.split("@");
  if (
    !local ||
    !domain ||
    domain.startsWith(".") ||
    domain.endsWith(".")
  ) {
    return "Enter a valid email address.";
  }
  return null;
}

export function validateRegistrationPassword(password: string): string | null {
  if (!password || !password.trim()) {
    return "Password must not be empty or whitespace-only.";
  }
  if (password.length < MIN_PASSWORD_LENGTH) {
    return `Password must be at least ${MIN_PASSWORD_LENGTH} characters long.`;
  }
  if (password.length > MAX_PASSWORD_LENGTH) {
    return `Password must not exceed ${MAX_PASSWORD_LENGTH} characters.`;
  }
  return null;
}

export function formatAuthErrorMessage(
  err: unknown,
  mode: "login" | "register" | "session",
): string {
  if (err instanceof ApiClientError) {
    if (err.isNetworkError || err.isTimeout) {
      return err.message;
    }
    if (err.status === 401) {
      return mode === "login"
        ? "Invalid email or password."
        : "Your session has expired or is invalid. Please sign in again.";
    }
    if (err.status === 409 && mode === "register") {
      return "An account with this email address already exists.";
    }
    if (err.status === 422) {
      return err.detail || "Please check your entered details and try again.";
    }
    if (err.status === 503) {
      return "Authentication service is temporarily unavailable. Please try again shortly.";
    }
    if (err.status >= 500) {
      return "Authentication service encountered a server error. Please try again later.";
    }
    return err.detail || "Authentication request failed.";
  }
  return mode === "register"
    ? "Unable to complete registration. Please try again."
    : "Unable to sign in. Please try again.";
}

export function registerUser(
  payload: AuthRegisterRequest,
  options?: { signal?: AbortSignal },
): Promise<AuthTokenResponse> {
  return apiPost<AuthTokenResponse>(
    "/auth/register",
    {
      email: payload.email.trim().toLowerCase(),
      password: payload.password,
    },
    {
      signal: options?.signal,
      skipAuth: true,
      skipSessionGuard: true,
    },
  );
}

export function loginUser(
  payload: AuthLoginRequest,
  options?: { signal?: AbortSignal },
): Promise<AuthTokenResponse> {
  return apiPost<AuthTokenResponse>(
    "/auth/login",
    {
      email: payload.email.trim().toLowerCase(),
      password: payload.password,
    },
    {
      signal: options?.signal,
      skipAuth: true,
      skipSessionGuard: true,
    },
  );
}

export function fetchCurrentUser(options?: {
  signal?: AbortSignal;
}): Promise<UserPublic> {
  return apiGet<UserPublic>("/auth/me", {
    signal: options?.signal,
  });
}

interface RedirectLocationState {
  from?: {
    pathname?: string;
    search?: string;
    hash?: string;
  };
}

export function resolveSafeRedirectTarget(state: unknown): string {
  const from = (state as RedirectLocationState | null)?.from;
  const pathname = typeof from?.pathname === "string" ? from.pathname : "";
  if (
    !pathname ||
    !pathname.startsWith("/") ||
    pathname.startsWith("//") ||
    pathname === "/login" ||
    pathname === "/register"
  ) {
    return "/chat";
  }
  const search = typeof from?.search === "string" ? from.search : "";
  const hash = typeof from?.hash === "string" ? from.hash : "";
  return `${pathname}${search}${hash}`;
}
