export interface UserPublic {
  id: string;
  email: string;
  is_active: boolean;
  role: string;
  created_at: string;
}

export interface AuthRegisterRequest {
  email: string;
  password: string;
}

export interface AuthLoginRequest {
  email: string;
  password: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_in: number;
  user: UserPublic;
}

export type AuthStatus =
  | "initializing"
  | "authenticated"
  | "unauthenticated"
  | "initialization_error";
