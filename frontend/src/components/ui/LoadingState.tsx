import { Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

export interface LoadingStateProps {
  mode?: "spinner" | "skeleton";
  label?: string;
  rows?: number;
  className?: string;
}

export function LoadingState({
  mode = "spinner",
  label = "Loading…",
  rows = 3,
  className,
}: LoadingStateProps) {
  if (mode === "skeleton") {
    return (
      <div
        role="status"
        aria-label={label}
        className={cn("space-y-3", className)}
      >
        {Array.from({ length: Math.max(1, rows) }).map((_, index) => (
          <div
            key={index}
            className="flex items-center gap-3 rounded-md border border-slate-100 bg-slate-50/60 p-3"
          >
            <div className="h-4 w-1/4 animate-pulse rounded bg-slate-200" />
            <div className="h-4 flex-1 animate-pulse rounded bg-slate-200" />
            <div className="h-4 w-16 animate-pulse rounded bg-slate-200" />
          </div>
        ))}
      </div>
    );
  }

  return (
    <div
      role="status"
      className={cn(
        "flex items-center justify-center gap-2.5 py-8 text-sm text-slate-500",
        className,
      )}
    >
      <Loader2 className="h-4 w-4 animate-spin text-indigo-600" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
