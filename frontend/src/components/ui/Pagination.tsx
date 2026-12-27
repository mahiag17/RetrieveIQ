import { ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "@/components/ui/Button";
import { cn } from "@/lib/utils";

export interface PaginationProps {
  total: number;
  limit: number;
  offset: number;
  onPageChange: (nextOffset: number) => void;
  disabled?: boolean;
  className?: string;
}

export function Pagination({
  total,
  limit,
  offset,
  onPageChange,
  disabled = false,
  className,
}: PaginationProps) {
  const safeLimit = Math.max(1, limit);
  const start = total === 0 ? 0 : offset + 1;
  const end = Math.min(total, offset + safeLimit);
  const hasPrevious = offset > 0;
  const hasNext = offset + safeLimit < total;

  return (
    <nav
      aria-label="Pagination"
      className={cn(
        "flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 px-4 py-3 text-xs text-slate-600",
        className,
      )}
    >
      <p className="tabular-nums">
        Showing <span className="font-medium text-slate-900">{start}</span>–
        <span className="font-medium text-slate-900">{end}</span> of{" "}
        <span className="font-medium text-slate-900">{total}</span>
      </p>
      <div className="flex items-center gap-2">
        <Button
          variant="outline"
          size="sm"
          disabled={disabled || !hasPrevious}
          onClick={() => onPageChange(Math.max(0, offset - safeLimit))}
          leftIcon={<ChevronLeft className="h-3.5 w-3.5" />}
        >
          Previous
        </Button>
        <Button
          variant="outline"
          size="sm"
          disabled={disabled || !hasNext}
          onClick={() => onPageChange(offset + safeLimit)}
        >
          <span>Next</span>
          <ChevronRight className="ml-1 inline h-3.5 w-3.5" />
        </Button>
      </div>
    </nav>
  );
}
