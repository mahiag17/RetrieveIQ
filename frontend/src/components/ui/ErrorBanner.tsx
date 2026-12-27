import { AlertCircle, X } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { cn } from "@/lib/utils";

export interface ErrorBannerProps {
  title?: string;
  message: string;
  onRetry?: () => void;
  onDismiss?: () => void;
  className?: string;
}

export function ErrorBanner({
  title = "Something went wrong",
  message,
  onRetry,
  onDismiss,
  className,
}: ErrorBannerProps) {
  return (
    <div
      role="alert"
      className={cn(
        "flex items-start justify-between gap-3 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-rose-900",
        className,
      )}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <AlertCircle
          className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
          aria-hidden="true"
        />
        <div className="min-w-0 text-xs">
          <p className="font-semibold text-rose-900">{title}</p>
          <p className="mt-0.5 break-words text-rose-800">{message}</p>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2">
        {onRetry && (
          <Button variant="outline" size="sm" onClick={onRetry}>
            Retry
          </Button>
        )}
        {onDismiss && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss error"
            className="rounded p-1 text-rose-600 transition-colors hover:bg-rose-100 hover:text-rose-900"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  );
}
