import { useEffect, useState } from "react";
import { BookOpen, X } from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import type { MessageCitation } from "@/types/conversation";

export interface CitationInspectorProps {
  citation: MessageCitation | null;
  onClose: () => void;
}

function useIsDesktop(): boolean {
  const getInitial = () => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return true;
    }
    return window.matchMedia("(min-width: 1024px)").matches;
  };

  const [isDesktop, setIsDesktop] = useState(getInitial);

  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mql = window.matchMedia("(min-width: 1024px)");
    const onChange = (event: MediaQueryListEvent) => {
      setIsDesktop(event.matches);
    };
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, []);

  return isDesktop;
}

function InspectorBody({
  citation,
  onClose,
}: {
  citation: MessageCitation;
  onClose: () => void;
}) {
  const labelNumber =
    citation.citation_number !== null ? `[${citation.citation_number}]` : "[?]";
  const excerpt = citation.excerpt?.trim() ?? "";

  return (
    <div className="flex h-full flex-col bg-white">
      <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3.5">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-indigo-50 text-indigo-600">
            <BookOpen className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-slate-900">
              Citation {labelNumber}
            </h3>
            <p className="text-[11px] text-slate-500">
              Source provenance & excerpt
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close citation inspector"
          className="rounded-md p-1 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4 text-xs">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Research Paper
          </p>
          <p className="mt-1 text-sm font-semibold text-slate-900">
            {citation.document_title}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="info">Page {citation.page}</Badge>
          <Badge tone="neutral">Citation {labelNumber}</Badge>
        </div>

        <div className="space-y-1.5 rounded-md border border-slate-200 bg-slate-50 p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-medium text-slate-500">
              Document ID
            </span>
            <code className="font-mono text-[11px] text-slate-800">
              {citation.doc_id}
            </code>
          </div>
          <div className="flex items-start justify-between gap-2">
            <span className="shrink-0 text-[11px] font-medium text-slate-500">
              Chunk ID
            </span>
            <code className="break-all text-right font-mono text-[11px] text-slate-800">
              {citation.chunk_id}
            </code>
          </div>
        </div>

        <div>
          <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Supporting Excerpt
          </p>
          <div className="mt-1.5 rounded-md border border-slate-200 bg-slate-50/70 p-3.5">
            {excerpt ? (
              <p className="whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                {excerpt}
              </p>
            ) : (
              <p className="text-xs italic text-slate-500">
                Excerpt unavailable for this citation.
              </p>
            )}
          </div>
        </div>

        <p className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-600">
          Verified against indexed passage on{" "}
          <span className="font-semibold text-slate-800">
            Page {citation.page}
          </span>{" "}
          of {citation.document_title}. Direct PDF page rendering is not enabled
          in the current backend API.
        </p>
      </div>
    </div>
  );
}

export function CitationInspector({ citation, onClose }: CitationInspectorProps) {
  const isDesktop = useIsDesktop();

  useEffect(() => {
    if (!citation || isDesktop) {
      return;
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [citation, isDesktop, onClose]);

  if (!citation) {
    return null;
  }

  if (isDesktop) {
    return (
      <aside
        aria-label="Citation inspector"
        className="w-80 shrink-0 overflow-hidden rounded-lg border border-slate-200 bg-white shadow-xs xl:w-96"
      >
        <InspectorBody citation={citation} onClose={onClose} />
      </aside>
    );
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Citation inspector"
      className="fixed inset-0 z-50 flex items-end justify-center bg-slate-900/40 backdrop-blur-[1px] sm:items-center sm:p-4"
      onClick={onClose}
    >
      <div
        className="max-h-[85vh] w-full overflow-hidden rounded-t-xl border border-slate-200 bg-white shadow-xl sm:max-w-lg sm:rounded-lg"
        onClick={(event) => event.stopPropagation()}
      >
        <InspectorBody citation={citation} onClose={onClose} />
      </div>
    </div>
  );
}
