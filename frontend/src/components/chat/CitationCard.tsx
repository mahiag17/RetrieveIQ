import { useState, type KeyboardEvent } from "react";
import { ChevronDown, ChevronUp, FileText } from "lucide-react";
import { cn } from "@/lib/utils";
import type { MessageCitation } from "@/types/conversation";

const COLLAPSED_EXCERPT_CHARS = 160;

export interface CitationCardProps {
  citation: MessageCitation;
  selected?: boolean;
  onSelect: (citation: MessageCitation) => void;
}

export function CitationCard({
  citation,
  selected = false,
  onSelect,
}: CitationCardProps) {
  const [expanded, setExpanded] = useState(false);

  const rawExcerpt = citation.excerpt?.trim() ?? "";
  const hasExcerpt = rawExcerpt.length > 0;
  const isLong = rawExcerpt.length > COLLAPSED_EXCERPT_CHARS;
  const displayedExcerpt =
    !hasExcerpt || expanded || !isLong
      ? rawExcerpt
      : `${rawExcerpt.slice(0, COLLAPSED_EXCERPT_CHARS).trimEnd()}…`;

  const labelNumber =
    citation.citation_number !== null ? `[${citation.citation_number}]` : "[?]";

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) {
      return;
    }
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelect(citation);
    }
  };

  return (
    <div
      role="button"
      tabIndex={0}
      aria-pressed={selected}
      aria-label={`Inspect citation ${labelNumber} from ${citation.document_title}, page ${citation.page}`}
      onClick={() => onSelect(citation)}
      onKeyDown={handleKeyDown}
      className={cn(
        "group w-full cursor-pointer rounded-md border p-3 text-left transition-colors",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500",
        selected
          ? "border-indigo-400 bg-indigo-50/70"
          : "border-slate-200 bg-slate-50/70 hover:border-indigo-300 hover:bg-white",
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-start gap-2">
          <span className="inline-flex shrink-0 items-center rounded bg-indigo-600 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white">
            {labelNumber}
          </span>
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold text-slate-900 group-hover:text-indigo-700">
              {citation.document_title}
            </p>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[11px] text-slate-500">
              <span className="inline-flex items-center gap-1">
                <FileText className="h-3 w-3 shrink-0" aria-hidden="true" />
                {citation.doc_id}
              </span>
              <span>·</span>
              <span className="truncate">{citation.chunk_id}</span>
            </div>
          </div>
        </div>

        <span className="shrink-0 rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700">
          Page {citation.page}
        </span>
      </div>

      <div className="mt-2 border-t border-slate-200/80 pt-2">
        {hasExcerpt ? (
          <>
            <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
              {displayedExcerpt}
            </p>
            {isLong && (
              <button
                type="button"
                onClick={(event) => {
                  event.stopPropagation();
                  setExpanded((prev) => !prev);
                }}
                className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-800 focus-visible:outline-none focus-visible:underline"
              >
                {expanded ? (
                  <>
                    <ChevronUp className="h-3 w-3" aria-hidden="true" />
                    Show less
                  </>
                ) : (
                  <>
                    <ChevronDown className="h-3 w-3" aria-hidden="true" />
                    Show full excerpt
                  </>
                )}
              </button>
            )}
          </>
        ) : (
          <p className="text-xs italic text-slate-500">
            Excerpt unavailable for this citation.
          </p>
        )}
      </div>
    </div>
  );
}
