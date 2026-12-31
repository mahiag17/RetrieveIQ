import { Fragment, type ReactNode } from "react";
import { Navigate, Outlet, useLocation } from "react-router-dom";
import { Button, Card, ErrorBanner, LoadingState } from "@/components/ui";
import { useAuth } from "@/hooks/useAuth";

export interface ProtectedRouteProps {
  children?: ReactNode;
}

export function ProtectedRoute({ children }: ProtectedRouteProps) {
  const {
    status,
    isAuthenticated,
    sessionEpoch,
    suppressReturnRedirect,
    initializationError,
    retryInitialization,
    logout,
  } = useAuth();
  const location = useLocation();

  if (status === "initializing") {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 bg-slate-50 px-4">
        <LoadingState label="Verifying session..." />
        <Button variant="outline" size="sm" onClick={logout}>
          Sign out
        </Button>
      </div>
    );
  }

  if (status === "initialization_error") {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 px-4">
        <div className="w-full max-w-md">
          <Card
            title="Unable to verify session"
            description="Your session could not be verified due to a temporary connection or server issue."
          >
            <div className="space-y-4">
              <ErrorBanner
                title="Session check failed"
                message={
                  initializationError ??
                  "Authentication service is temporarily unavailable. Please retry."
                }
              />
              <div className="flex justify-end gap-2">
                <Button variant="outline" size="sm" onClick={logout}>
                  Sign out
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => void retryInitialization()}
                >
                  Retry verification
                </Button>
              </div>
            </div>
          </Card>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return (
      <Navigate
        to="/login"
        replace
        state={suppressReturnRedirect ? undefined : { from: location }}
      />
    );
  }

  return <Fragment key={sessionEpoch}>{children ?? <Outlet />}</Fragment>;
}
