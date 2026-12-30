import { useState, type ReactNode } from "react";
import { AlertTriangle, ChevronDown, ChevronUp, ShieldCheck } from "lucide-react";
import { CitationCard } from "@/components/chat/CitationCard";
import { Badge } from "@/components/ui/Badge";
import { cn } from "@/lib/utils";
import type {
  Message,
  MessageCitation,
  TurnDiagnostics,
} from "@/types/conversation";

export interface MessageBubbleProps {
  message: Message;
  turnDiagnostics?: TurnDiagnostics;
  selectedCitationId: string | null;
  onSelectCitation: (citation: MessageCitation) => void;
}

const CITATION_TOKEN_RE = /(\[\d+\])/g;

function isLikelyAbstentionText(content: string): boolean {
  const lowered = content.toLowerCase();
  return (
    lowered.includes("insufficient information") ||
    lowered.includes("insufficient verified evidence") ||
    lowered.includes("do not contain enough information") ||
    lowered.includes("cannot verify")
  );
}

function formatMessageTime(
  iso: string | null | undefined,
  now: Date = new Date(),
): string {
  if (!iso) {
    return "";
  }
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return "";
  }

  const isSameDay =
    parsed.getFullYear() === now.getFullYear() &&
    parsed.getMonth() === now.getMonth() &&
    parsed.getDate() === now.getDate();

  if (isSameDay) {
    return parsed.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  const includeYear = parsed.getFullYear() !== now.getFullYear();
  return parsed.toLocaleString(undefined, {
    ...(includeYear ? { year: "numeric" } : {}),
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function renderContentWithClickableCitations(
  content: string,
  citations: MessageCitation[],
  onSelectCitation: (citation: MessageCitation) => void,
): ReactNode {
  if (citations.length === 0) {
    return content;
  }

  const citationByNumber = new Map<number, MessageCitation>();
  for (const cit of citations) {
    if (cit.citation_number !== null && !citationByNumber.has(cit.citation_number)) {
      citationByNumber.set(cit.citation_number, cit);
    }
  }

  if (citationByNumber.size === 0) {
    return content;
  }

  const parts = content.split(CITATION_TOKEN_RE);
  return parts.map((part, index) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (!match) {
      return part;
    }
    const num = Number(match[1]);
    const matched = citationByNumber.get(num);
    if (!matched) {
      return part;
    }
    return (
      <button
        key={`${part}-${index}`}
        type="button"
        onClick={() => onSelectCitation(matched)}
        aria-label={`Inspect citation ${num}: ${matched.document_title}, page ${matched.page}`}
        className="mx-0.5 inline-flex items-center rounded bg-indigo-100 px-1 py-0.2 font-mono text-[11px] font-semibold text-indigo-800 transition-colors hover:bg-indigo-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
      >
        {part}
      </button>
    );
  });
}

export function MessageBubble({
  message,
  turnDiagnostics,
  selectedCitationId,
  onSelectCitation,
}: MessageBubbleProps) {
  const [showDetails, setShowDetails] = useState(false);

  const isUser = message.role === "user";
  const isAbstained =
    !isUser &&
    (turnDiagnostics?.abstained === true ||
      (message.citations.length === 0 &&
        isLikelyAbstentionText(message.content)));
  const timestamp = formatMessageTime(message.created_at);
  const fullTimestampTitle = (() => {
    const parsed = new Date(message.created_at);
    return Number.isNaN(parsed.getTime()) ? undefined : parsed.toLocaleString();
  })();

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-lg border border-indigo-200 bg-indigo-600 px-4 py-3 text-white shadow-xs sm:max-w-[75%]">
          <div className="mb-1 flex items-center justify-between gap-4 text-[11px] text-indigo-100">
            <span className="font-medium">You</span>
            {timestamp && (
              <span className="tabular-nums" title={fullTimestampTitle}>
                {timestamp}
              </span>
            )}
          </div>
          <p className="whitespace-pre-wrap text-sm leading-relaxed">
            {message.content}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start">
      <div
        className={cn(
          "w-full max-w-[95%] rounded-lg border bg-white px-4 py-3.5 shadow-xs sm:max-w-[88%]",
          isAbstained ? "border-amber-200" : "border-slate-200",
        )}
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-slate-900">
              RetrieveIQ
            </span>
            {isAbstained ? (
              <Badge tone="processing" dot>
                Insufficient Evidence
              </Badge>
            ) : message.citations.length > 0 ? (
              <Badge tone="completed" dot>
                {message.citations.length}{" "}
                {message.citations.length === 1 ? "Citation" : "Citations"}
              </Badge>
            ) : null}
          </div>
          {timestamp && (
            <span
              className="text-[11px] tabular-nums text-slate-400"
              title={fullTimestampTitle}
            >
              {timestamp}
            </span>
          )}
        </div>

        {isAbstained && (
          <div
            role="note"
            className="mb-2.5 flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
          >
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
              aria-hidden="true"
            />
            <span>
              The assistant abstained because the retrieved research paper
              passages did not contain sufficient verified evidence to answer
              this question.
            </span>
          </div>
        )}

        <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
          {renderContentWithClickableCitations(
            message.content,
            message.citations,
            onSelectCitation,
          )}
        </div>

        {turnDiagnostics && (
          <div className="mt-3 border-t border-slate-100 pt-2">
            <button
              type="button"
              onClick={() => setShowDetails((prev) => !prev)}
              className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-500 hover:text-slate-800 focus-visible:outline-none focus-visible:underline"
            >
              <ShieldCheck className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
              <span>Evidence & agent details</span>
              {showDetails ? (
                <ChevronUp className="h-3 w-3" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3 w-3" aria-hidden="true" />
              )}
            </button>

            {showDetails && (
              <dl className="mt-2 grid grid-cols-2 gap-2 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] sm:grid-cols-4">
                <div>
                  <dt className="text-slate-500">Evidence Grade</dt>
                  <dd className="font-mono font-medium text-slate-800">
                    {turnDiagnostics.evidence_grade ?? "—"}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Retrieval Attempts</dt>
                  <dd className="font-mono font-medium tabular-nums text-slate-800">
                    {turnDiagnostics.retrieval_attempts}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Query Rewrites</dt>
                  <dd className="font-mono font-medium tabular-nums text-slate-800">
                    {turnDiagnostics.retry_count}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Provenance Check</dt>
                  <dd className="font-mono font-medium text-slate-800">
                    {turnDiagnostics.verification_is_valid ? "valid" : "failed"}
                  </dd>
                </div>
              </dl>
            )}
          </div>
        )}

        {message.citations.length > 0 && (
          <div className="mt-3.5 space-y-2 border-t border-slate-200 pt-3">
            <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
              Verified Sources
            </p>
            <div className="grid grid-cols-1 gap-2">
              {message.citations.map((citation) => (
                <CitationCard
                  key={citation.id}
                  citation={citation}
                  selected={selectedCitationId === citation.id}
                  onSelect={onSelectCitation}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
