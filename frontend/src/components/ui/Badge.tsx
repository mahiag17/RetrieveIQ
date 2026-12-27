import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import type { BadgeTone } from "@/types/common";

export interface BadgeProps {
  tone?: BadgeTone;
  children: ReactNode;
  dot?: boolean;
  className?: string;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  pending: "bg-slate-100 text-slate-700 border-slate-200",
  processing: "bg-amber-50 text-amber-800 border-amber-200",
  completed: "bg-emerald-50 text-emerald-800 border-emerald-200",
  failed: "bg-rose-50 text-rose-800 border-rose-200",
  info: "bg-indigo-50 text-indigo-700 border-indigo-200",
  neutral: "bg-zinc-100 text-zinc-700 border-zinc-200",
};

const DOT_CLASSES: Record<BadgeTone, string> = {
  pending: "bg-slate-500",
  processing: "bg-amber-500",
  completed: "bg-emerald-500",
  failed: "bg-rose-500",
  info: "bg-indigo-500",
  neutral: "bg-zinc-500",
};

export function Badge({
  tone = "neutral",
  children,
  dot = false,
  className,
}: BadgeProps) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium",
        TONE_CLASSES[tone],
        className,
      )}
    >
      {dot && (
        <span
          className={cn("h-1.5 w-1.5 rounded-full shrink-0", DOT_CLASSES[tone])}
          aria-hidden="true"
        />
      )}
      <span>{children}</span>
    </span>
  );
}
