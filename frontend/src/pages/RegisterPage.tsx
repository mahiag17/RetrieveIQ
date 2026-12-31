import { useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { BookOpenCheck, UserPlus } from "lucide-react";
import { Button, Card, ErrorBanner, LoadingState } from "@/components/ui";
import { useAuth } from "@/hooks/useAuth";
import {
  formatAuthErrorMessage,
  MAX_PASSWORD_LENGTH,
  MIN_PASSWORD_LENGTH,
  resolveSafeRedirectTarget,
  validateEmailInput,
  validateRegistrationPassword,
} from "@/services/authService";

export function RegisterPage() {
  const { status, isAuthenticated, register } = useAuth();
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

    const emailError = validateEmailInput(email);
    if (emailError) {
      setErrorMessage(emailError);
      return;
    }
    const passwordError = validateRegistrationPassword(password);
    if (passwordError) {
      setErrorMessage(passwordError);
      return;
    }

    setErrorMessage(null);
    setIsSubmitting(true);
    try {
      await register({ email, password });
      navigate(redirectTarget, { replace: true });
    } catch (err) {
      setErrorMessage(formatAuthErrorMessage(err, "register"));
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
            Create your RetrieveIQ account
          </h1>
          <p className="mt-1 text-xs text-slate-500">
            Upload private research papers and keep isolated conversation history.
          </p>
        </div>

        <Card>
          <form onSubmit={(e) => void handleSubmit(e)} noValidate className="space-y-4">
            {errorMessage && (
              <ErrorBanner
                title="Registration failed"
                message={errorMessage}
                onDismiss={() => setErrorMessage(null)}
              />
            )}

            <div>
              <label
                htmlFor="register-email"
                className="block text-xs font-medium text-slate-700"
              >
                Email address
              </label>
              <input
                id="register-email"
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
                htmlFor="register-password"
                className="block text-xs font-medium text-slate-700"
              >
                Password
              </label>
              <input
                id="register-password"
                name="password"
                type="password"
                autoComplete="new-password"
                minLength={MIN_PASSWORD_LENGTH}
                maxLength={MAX_PASSWORD_LENGTH}
                required
                disabled={isSubmitting}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="8–128 characters"
                className="mt-1 block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20 disabled:bg-slate-100"
              />
              <p className="mt-1 text-[11px] text-slate-500">
                Use between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters.
              </p>
            </div>

            <Button
              type="submit"
              className="w-full"
              loading={isSubmitting}
              leftIcon={<UserPlus className="h-4 w-4" aria-hidden="true" />}
            >
              {isSubmitting ? "Creating account…" : "Create account"}
            </Button>
          </form>

          <p className="mt-4 border-t border-slate-100 pt-4 text-center text-xs text-slate-600">
            Already have an account?{" "}
            <Link
              to="/login"
              state={location.state}
              className="font-medium text-indigo-600 hover:text-indigo-500"
            >
              Sign in
            </Link>
          </p>
        </Card>
      </div>
    </div>
  );
}
