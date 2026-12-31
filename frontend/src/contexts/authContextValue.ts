import { createContext } from "react";
import type {
  AuthLoginRequest,
  AuthRegisterRequest,
  AuthStatus,
  UserPublic,
} from "@/types/auth";

export interface AuthContextValue {
  user: UserPublic | null;
  status: AuthStatus;
  isAuthenticated: boolean;
  isLoading: boolean;
  sessionEpoch: number;
  suppressReturnRedirect: boolean;
  sessionExpiredNotice: string | null;
  initializationError: string | null;
  clearSessionExpiredNotice: () => void;
  login: (payload: AuthLoginRequest) => Promise<UserPublic>;
  register: (payload: AuthRegisterRequest) => Promise<UserPublic>;
  logout: () => void;
  refreshUser: () => Promise<UserPublic | null>;
  retryInitialization: () => Promise<void>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);
