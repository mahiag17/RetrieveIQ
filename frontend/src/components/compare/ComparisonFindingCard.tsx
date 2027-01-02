import { useState } from "react";
import { ChevronDown, ChevronUp, FileText } from "lucide-react";
import { Badge } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { BadgeTone } from "@/types/common";
import type { ComparisonFinding, ComparisonOutcome } from "@/types/comparison";

const EXCERPT_PREVIEW_CHARS = 180;

const OUTCOME_BADGE: Record<
  ComparisonOutcome,
  { tone: BadgeTone; label: string; borderClass: string }
> = {
  contradiction: {
    tone: "failed",
    label: "Contradiction",
    borderClass: "border-rose-200 bg-rose-50/30",
  },
  no_contradiction: {
    tone: "completed",
    label: "No Contradiction",
    borderClass: "border-emerald-200 bg-emerald-50/30",
  },
  incomparable: {
    tone: "processing",
    label: "Incomparable",
    borderClass: "border-amber-200 bg-amber-50/30",
  },
  uncertain: {
    tone: "info",
    label: "Uncertain",
    borderClass: "border-indigo-200 bg-indigo-50/30",
  },
  insufficient_evidence: {
    tone: "neutral",
    label: "Insufficient Evidence",
    borderClass: "border-slate-200 bg-slate-50/50",
  },
};

function formatEnumLabel(value: string): string {
  return value
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

interface FindingSideProps {
  sideLabel: "Source A" | "Source B";
  title: string;
  docId: string;
  page: number;
  claimText: string;
  sourceExcerpt: string;
  evidenceSpan?: string | null;
}

function FindingSidePanel({
  sideLabel,
  title,
  docId,
  page,
  claimText,
  sourceExcerpt,
  evidenceSpan,
}: FindingSideProps) {
  const [expanded, setExpanded] = useState(false);
  const trimmedExcerpt = sourceExcerpt.trim();
  const isLong = trimmedExcerpt.length > EXCERPT_PREVIEW_CHARS;
  const displayedExcerpt =
    expanded || !isLong
      ? trimmedExcerpt
      : `${trimmedExcerpt.slice(0, EXCERPT_PREVIEW_CHARS).trimEnd()}…`;

  return (
    <div className="rounded-md border border-slate-200 bg-white p-3.5">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <span className="block text-[11px] font-semibold uppercase tracking-wide text-slate-400">
            {sideLabel}
          </span>
          <p className="truncate text-xs font-semibold text-slate-900">
            {title}
          </p>
          <p className="mt-0.5 inline-flex items-center gap-1 font-mono text-[11px] text-slate-500">
            <FileText className="h-3 w-3 shrink-0" aria-hidden="true" />
            <span className="truncate">{docId}</span>
          </p>
        </div>

        <span className="shrink-0 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700">
          Page {page}
        </span>
      </div>

      <p className="mt-2.5 text-xs font-medium leading-relaxed text-slate-800">
        {claimText}
      </p>

      {evidenceSpan && (
        <p className="mt-2 rounded border border-indigo-100 bg-indigo-50/50 px-2.5 py-1.5 text-[11px] text-indigo-900">
          <span className="font-semibold">Evidence span:</span> “{evidenceSpan}”
        </p>
      )}

      {trimmedExcerpt && (
        <div className="mt-2.5 border-t border-slate-100 pt-2">
          <p className="text-[11px] font-medium text-slate-500">
            Source excerpt
          </p>
          <p className="mt-1 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
            {displayedExcerpt}
          </p>
          {isLong && (
            <button
              type="button"
              onClick={() => setExpanded((prev) => !prev)}
              className="mt-1 inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-800"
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
        </div>
      )}
    </div>
  );
}

export interface ComparisonFindingCardProps {
  finding: ComparisonFinding;
}

export function ComparisonFindingCard({ finding }: ComparisonFindingCardProps) {
  const outcomeMeta = OUTCOME_BADGE[finding.outcome];

  return (
    <article
      className={cn(
        "rounded-lg border p-4 shadow-2xs",
        outcomeMeta.borderClass,
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone={outcomeMeta.tone} dot>
            {outcomeMeta.label}
          </Badge>
          {finding.category && (
            <Badge tone="neutral">{formatEnumLabel(finding.category)}</Badge>
          )}
          <Badge tone="neutral">
            Confidence: {formatEnumLabel(finding.confidence)}
          </Badge>
        </div>

        <span className="font-mono text-[11px] text-slate-400">
          {finding.finding_id}
        </span>
      </div>

      <p className="mt-3 text-sm leading-relaxed text-slate-800">
        {finding.explanation}
      </p>

      {finding.setting_differences && (
        <div className="mt-2.5 rounded-md border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-amber-950">
          <span className="font-semibold">Setting / context differences: </span>
          {finding.setting_differences}
        </div>
      )}

      {finding.uncertainty_reason && (
        <div className="mt-2.5 rounded-md border border-indigo-200 bg-indigo-50/70 px-3 py-2 text-xs text-indigo-950">
          <span className="font-semibold">Uncertainty reason: </span>
          {finding.uncertainty_reason}
        </div>
      )}

      <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-2">
        <FindingSidePanel
          sideLabel="Source A"
          title={finding.doc_a_title}
          docId={finding.doc_a_id}
          page={finding.page_a}
          claimText={finding.claim_a_text}
          sourceExcerpt={finding.source_excerpt_a}
          evidenceSpan={finding.evidence_span_a}
        />
        <FindingSidePanel
          sideLabel="Source B"
          title={finding.doc_b_title}
          docId={finding.doc_b_id}
          page={finding.page_b}
          claimText={finding.claim_b_text}
          sourceExcerpt={finding.source_excerpt_b}
          evidenceSpan={finding.evidence_span_b}
        />
      </div>
    </article>
  );
}
