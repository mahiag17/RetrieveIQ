import { useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { BookOpenCheck, LogIn } from "lucide-react";
import { Button, Card, ErrorBanner, LoadingState } from "@/components/ui";
import { useAuth } from "@/hooks/useAuth";
import {
  formatAuthErrorMessage,
  resolveSafeRedirectTarget,
  validateEmailInput,
} from "@/services/authService";

export function LoginPage() {
  const {
    status,
    isAuthenticated,
    login,
    sessionExpiredNotice,
    clearSessionExpiredNotice,
  } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const redirectTarget = resolveSafeRedirectTarget(location.state);

  if (status === "initializing") {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50">
        <LoadingState label="Verifying session…" />
      </div>
    );
  }

  if (isAuthenticated) {
    return <Navigate to={redirectTarget} replace />;
  }

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    clearSessionExpiredNotice();

    const emailError = validateEmailInput(email);
    if (emailError) {
      setErrorMessage(emailError);
      return;
    }
    if (!password) {
      setErrorMessage("Password is required.");
      return;
    }

    setErrorMessage(null);
    setIsSubmitting(true);
    try {
      await login({ email, password });
      navigate(redirectTarget, { replace: true });
    } catch (err) {
      setErrorMessage(formatAuthErrorMessage(err, "login"));
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 px-4 py-12 sm:px-6">
      <div className="w-full max-w-md space-y-6">
        <div className="flex flex-col items-center text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-xs">
            <BookOpenCheck className="h-5 w-5" aria-hidden="true" />
          </div>
          <h1 className="mt-3 text-xl font-semibold tracking-tight text-slate-900">
            Sign in to RetrieveIQ
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Access your research library, cited conversations, and evaluations.
          </p>
        </div>

        <Card>
          <form onSubmit={(e) => void handleSubmit(e)} noValidate className="space-y-4">
            {sessionExpiredNotice && !errorMessage && (
              <ErrorBanner
                title="Session expired"
                message={sessionExpiredNotice}
                onDismiss={clearSessionExpiredNotice}
              />
            )}

            {errorMessage && (
              <ErrorBanner
                title="Sign in failed"
                message={errorMessage}
                onDismiss={() => setErrorMessage(null)}
              />
            )}

            <div>
              <label
                htmlFor="login-email"
                className="block text-xs font-medium text-slate-700"
              >
                Email address
              </label>
              <input
                id="login-email"
                name="email"
                type="email"
                autoComplete="email"
                required
                disabled={isSubmitting}
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="researcher@example.com"
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:bg-slate-100"
              />
            </div>

            <div>
              <label
                htmlFor="login-password"
                className="block text-xs font-medium text-slate-700"
              >
                Password
              </label>
              <input
                id="login-password"
                name="password"
                type="password"
                autoComplete="current-password"
                required
                disabled={isSubmitting}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Enter your password"
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:bg-slate-100"
              />
            </div>

            <Button
              type="submit"
              className="w-full"
              loading={isSubmitting}
              leftIcon={<LogIn className="h-4 w-4" aria-hidden="true" />}
            >
              {isSubmitting ? "Signing in…" : "Sign in"}
            </Button>
          </form>

          <p className="mt-4 border-t border-slate-100 pt-4 text-center text-xs text-slate-600">
            Don&apos;t have an account?{" "}
            <Link
              to="/register"
              state={location.state}
              className="font-medium text-indigo-600 hover:text-indigo-500"
            >
              Create an account
            </Link>
          </p>
        </Card>
      </div>
    </div>
  );
}
