/**
 * Frontend API configuration helpers.
 * Stage 1 uses environment-based defaults only; live API requests are wired in Stage 2+.
 */
export const API_BASE_URL: string =
  import.meta.env.VITE_API_BASE_URL?.trim() || "/api";
