import { useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileSearch,
  Info,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { ComparisonFindingCard } from "@/components/compare/ComparisonFindingCard";
import { Badge, Button, Card, EmptyState } from "@/components/ui";
import { cn } from "@/lib/utils";
import type { BadgeTone } from "@/types/common";
import type {
  ComparisonExtractedClaim,
  ComparisonFinding,
  ComparisonOutcome,
  ComparisonVerificationStatus,
  DocumentCompareResponse,
} from "@/types/comparison";

type OutcomeFilter = "all" | ComparisonOutcome;

const OUTCOME_GROUPS: Array<{
  outcome: ComparisonOutcome;
  title: string;
  emptyText: string;
}> = [
  {
    outcome: "contradiction",
    title: "Contradictions",
    emptyText: "No direct contradictions were detected across verified pairs.",
  },
  {
    outcome: "no_contradiction",
    title: "Agreements / No Contradiction",
    emptyText: "No non-contradicting cross-document pairs matched the filter.",
  },
  {
    outcome: "incomparable",
    title: "Incomparable Claims",
    emptyText: "No incomparable claim pairs were recorded.",
  },
  {
    outcome: "uncertain",
    title: "Uncertain Findings",
    emptyText: "No uncertain findings were reported.",
  },
  {
    outcome: "insufficient_evidence",
    title: "Insufficient Evidence",
    emptyText: "No insufficient-evidence pair findings were recorded.",
  },
];

const VERIFICATION_META: Record<
  ComparisonVerificationStatus,
  {
    tone: BadgeTone;
    label: string;
    heading: string;
    containerClass: string;
    icon: "ok" | "warn" | "fail" | "info";
  }
> = {
  verified: {
    tone: "completed",
    label: "verified",
    heading: "Citation provenance verified",
    containerClass: "border-emerald-200 bg-emerald-50/70 text-emerald-950",
    icon: "ok",
  },
  partially_verified: {
    tone: "processing",
    label: "partially_verified",
    heading: "Partially verified findings",
    containerClass: "border-amber-200 bg-amber-50/80 text-amber-950",
    icon: "warn",
  },
  rejected: {
    tone: "failed",
    label: "rejected",
    heading: "Verification rejected",
    containerClass: "border-rose-200 bg-rose-50 text-rose-950",
    icon: "fail",
  },
  not_applicable: {
    tone: "neutral",
    label: "not_applicable",
    heading: "Verification not applicable",
    containerClass: "border-slate-200 bg-slate-50 text-slate-900",
    icon: "info",
  },
};

function ClaimExcerptPreview({ excerpt }: { excerpt: string }) {
  const [expanded, setExpanded] = useState(false);
  const trimmed = excerpt.trim();
  if (!trimmed) {
    return null;
  }
  const isLong = trimmed.length > 180;
  const shown =
    expanded || !isLong ? trimmed : `${trimmed.slice(0, 180).trimEnd()}…`;

  return (
    <div className="mt-2 border-t border-slate-100 pt-2">
      <p className="text-[11px] font-medium text-slate-500">Evidence excerpt</p>
      <p className="mt-0.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-600">
        {shown}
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
  );
}

function ClaimCard({ claim }: { claim: ComparisonExtractedClaim }) {
  return (
    <div className="rounded-md border border-slate-200 bg-white p-3.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="text-xs font-semibold text-slate-900">
            {claim.document_title}
          </p>
          <p className="font-mono text-[11px] text-slate-500">
            {claim.doc_id} · {claim.chunk_id}
          </p>
        </div>
        <span className="shrink-0 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700">
          Page {claim.page}
        </span>
      </div>

      <p className="mt-2 text-xs leading-relaxed text-slate-800">
        {claim.claim_text}
      </p>

      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
        <Badge tone="info">Topic: {claim.topic}</Badge>
        {claim.metric && <Badge tone="neutral">Metric: {claim.metric}</Badge>}
        {claim.dataset && <Badge tone="neutral">Dataset: {claim.dataset}</Badge>}
        {claim.reported_value && (
          <Badge tone="completed">Value: {claim.reported_value}</Badge>
        )}
        {claim.setting && <Badge tone="neutral">Setting: {claim.setting}</Badge>}
        {claim.polarity && (
          <Badge tone="neutral">Polarity: {claim.polarity}</Badge>
        )}
      </div>

      {claim.evidence_span && (
        <p className="mt-2 rounded border border-indigo-100 bg-indigo-50/50 px-2.5 py-1.5 text-[11px] text-indigo-900">
          <span className="font-semibold">Evidence span:</span> “{claim.evidence_span}”
        </p>
      )}

      <ClaimExcerptPreview excerpt={claim.source_excerpt} />
    </div>
  );
}

export interface ComparisonResultsSectionProps {
  result: DocumentCompareResponse;
  onClearResults: () => void;
}

export function ComparisonResultsSection({
  result,
  onClearResults,
}: ComparisonResultsSectionProps) {
  const [outcomeFilter, setOutcomeFilter] = useState<OutcomeFilter>("all");
  const [showRejections, setShowRejections] = useState(false);

  const verificationMeta = VERIFICATION_META[result.verification_status];

  const groupedFindings = useMemo(() => {
    const map = new Map<ComparisonOutcome, ComparisonFinding[]>();
    for (const group of OUTCOME_GROUPS) {
      map.set(group.outcome, []);
    }
    for (const finding of result.findings) {
      const bucket = map.get(finding.outcome);
      if (bucket) {
        bucket.push(finding);
      }
    }
    return map;
  }, [result.findings]);

  const filterButtons: Array<{
    key: OutcomeFilter;
    label: string;
    count: number;
  }> = [
    { key: "all", label: "All Findings", count: result.findings.length },
    {
      key: "contradiction",
      label: "Contradiction",
      count: result.counts.contradiction_count,
    },
    {
      key: "no_contradiction",
      label: "No Contradiction",
      count: result.counts.no_contradiction_count,
    },
    {
      key: "incomparable",
      label: "Incomparable",
      count: result.counts.incomparable_count,
    },
    {
      key: "uncertain",
      label: "Uncertain",
      count: result.counts.uncertain_count,
    },
    {
      key: "insufficient_evidence",
      label: "Insufficient Evidence",
      count: result.counts.insufficient_evidence_count,
    },
  ];

  const visibleFindings =
    outcomeFilter === "all"
      ? result.findings
      : result.findings.filter((f) => f.outcome === outcomeFilter);

  return (
    <div className="space-y-6">
      {/* A. Comparison Overview */}
      <Card
        title="Comparison Overview"
        description={
          result.focus_topic
            ? `Focus topic: ${result.focus_topic}`
            : "General cross-document comparison"
        }
        action={
          <Button
            variant="outline"
            size="sm"
            onClick={onClearResults}
            leftIcon={<RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />}
          >
            New comparison
          </Button>
        }
      >
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-md border border-slate-200 bg-slate-50/70 p-3">
            <p className="text-[11px] font-medium text-slate-500">
              Total retrieved passages
            </p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {result.counts.total_passages_retrieved}
            </p>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50/70 p-3">
            <p className="text-[11px] font-medium text-slate-500">
              Extracted claims
            </p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {result.counts.extracted_claim_count}
            </p>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50/70 p-3">
            <p className="text-[11px] font-medium text-slate-500">
              Verified findings
            </p>
            <p className="mt-1 text-lg font-semibold text-slate-900">
              {result.counts.verified_finding_count}
            </p>
          </div>
          <div className="rounded-md border border-slate-200 bg-slate-50/70 p-3">
            <p className="text-[11px] font-medium text-slate-500">
              Abstention status
            </p>
            <div className="mt-1.5">
              <Badge tone={result.abstained ? "processing" : "completed"} dot>
                {result.abstained ? "Abstained" : "Completed"}
              </Badge>
            </div>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-slate-700">Selected documents:</span>
            {result.documents.map((doc) => (
              <Badge key={doc.doc_id} tone="neutral">
                {doc.title}
              </Badge>
            ))}
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            Comparison ID: {result.comparison_id}
          </span>
        </div>
      </Card>

      {/* E. Verification Status & Limitations */}
      <section
        aria-label="Citation verification status"
        className={cn("rounded-lg border p-4", verificationMeta.containerClass)}
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-2.5 min-w-0">
            {verificationMeta.icon === "ok" && (
              <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600" aria-hidden="true" />
            )}
            {verificationMeta.icon === "warn" && (
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" aria-hidden="true" />
            )}
            {verificationMeta.icon === "fail" && (
              <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" aria-hidden="true" />
            )}
            {verificationMeta.icon === "info" && (
              <Info className="mt-0.5 h-5 w-5 shrink-0 text-slate-600" aria-hidden="true" />
            )}

            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold">
                  {verificationMeta.heading}
                </h2>
                <Badge tone={verificationMeta.tone}>
                  {verificationMeta.label}
                </Badge>
                <Badge tone="neutral">
                  Verified: {result.counts.verified_finding_count} · Rejected:{" "}
                  {result.counts.rejected_finding_count}
                </Badge>
              </div>
              <p className="mt-1 text-xs leading-relaxed opacity-90">
                {result.verification_limitations}
              </p>
              {!result.semantic_faithfulness_checked && (
                <p className="mt-1 text-[11px] font-medium opacity-85">
                  Structural & provenance check only: semantic entailment was not
                  verified (semantic_faithfulness_checked: false).
                </p>
              )}
            </div>
          </div>

          {result.rejection_reasons.length > 0 && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => setShowRejections((prev) => !prev)}
            >
              {showRejections
                ? "Hide rejection details"
                : `View rejection reasons (${result.rejection_reasons.length})`}
            </Button>
          )}
        </div>

        {showRejections && result.rejection_reasons.length > 0 && (
          <ul className="mt-3 list-disc space-y-1 border-t border-current/15 pl-5 pt-2.5 text-xs">
            {result.rejection_reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        )}
      </section>

      {/* F. Abstention and Evidence Gaps */}
      {(result.abstained || result.coverage_warnings.length > 0) && (
        <section
          aria-label="Abstention and evidence gaps"
          className="rounded-lg border border-amber-200 bg-amber-50/70 p-4 text-amber-950"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
              aria-hidden="true"
            />
            <div className="min-w-0 space-y-1.5 text-xs">
              <h2 className="text-sm font-semibold">
                {result.abstained
                  ? "Abstention / Conservative Output Notice"
                  : "Document Coverage Warnings"}
              </h2>
              {result.abstention_reason && (
                <p className="leading-relaxed">{result.abstention_reason}</p>
              )}
              {result.coverage_warnings.length > 0 && (
                <ul className="list-disc space-y-1 pl-4">
                  {result.coverage_warnings.map((warning, idx) => (
                    <li key={idx}>{warning}</li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </section>
      )}

      {/* B. Document Coverage */}
      <Card
        title="Document Coverage"
        description="Retrieved passage and extracted claim counts for each selected document"
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {result.documents.map((doc) => (
            <div
              key={doc.doc_id}
              className="flex flex-col justify-between gap-2 rounded-md border border-slate-200 bg-slate-50/60 p-3.5"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-slate-900">
                    {doc.title}
                  </p>
                  <p className="truncate font-mono text-[11px] text-slate-500">
                    {doc.doc_id} · {doc.page_count} pages
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  {doc.is_shared && <Badge tone="info">Shared</Badge>}
                  <Badge
                    tone={doc.has_sufficient_evidence ? "completed" : "failed"}
                    dot
                  >
                    {doc.has_sufficient_evidence
                      ? "Sufficient evidence"
                      : "Insufficient evidence"}
                  </Badge>
                </div>
              </div>

              <div className="flex items-center gap-4 border-t border-slate-200/80 pt-2 text-xs text-slate-600">
                <span>
                  Passages:{" "}
                  <strong className="font-semibold text-slate-900">
                    {doc.retrieved_passage_count}
                  </strong>
                </span>
                <span>
                  Claims:{" "}
                  <strong className="font-semibold text-slate-900">
                    {doc.extracted_claim_count}
                  </strong>
                </span>
              </div>
            </div>
          ))}
        </div>
      </Card>

      {/* D. Comparison Findings */}
      <Card
        title="Comparison Findings"
        description="Distinct cross-document outcomes verified against retrieved claim provenance"
      >
        <div
          role="tablist"
          aria-label="Filter comparison findings by outcome"
          className="mb-4 flex flex-wrap gap-2"
        >
          {filterButtons.map((btn) => {
            const active = outcomeFilter === btn.key;
            return (
              <button
                key={btn.key}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setOutcomeFilter(btn.key)}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors",
                  active
                    ? "border-indigo-300 bg-indigo-50 text-indigo-700"
                    : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50 hover:text-slate-900",
                )}
              >
                <span>{btn.label}</span>
                <span
                  className={cn(
                    "rounded px-1.5 py-0.2 font-mono text-[11px]",
                    active ? "bg-indigo-100 text-indigo-800" : "bg-slate-100 text-slate-700",
                  )}
                >
                  {btn.count}
                </span>
              </button>
            );
          })}
        </div>

        {result.findings.length === 0 ? (
          <EmptyState
            icon={<FileSearch className="h-5 w-5" aria-hidden="true" />}
            title={
              result.verification_status === "rejected"
                ? "All findings failed provenance verification"
                : "No verified comparison findings"
            }
            description={
              result.abstention_reason ||
              "No cross-document contradictions, agreements, or incomparable findings passed verification for this selection."
            }
          />
        ) : outcomeFilter === "all" ? (
          <div className="space-y-6">
            {OUTCOME_GROUPS.map((group) => {
              const items = groupedFindings.get(group.outcome) ?? [];
              if (items.length === 0) {
                return null;
              }
              return (
                <div key={group.outcome} className="space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-1.5">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                      {group.title} ({items.length})
                    </h3>
                  </div>
                  <div className="space-y-3">
                    {items.map((finding) => (
                      <ComparisonFindingCard
                        key={finding.finding_id}
                        finding={finding}
                      />
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        ) : visibleFindings.length === 0 ? (
          <EmptyState
            icon={<CheckCircle2 className="h-5 w-5" aria-hidden="true" />}
            title="No findings in this category"
            description={
              OUTCOME_GROUPS.find((g) => g.outcome === outcomeFilter)
                ?.emptyText ?? "No findings match the selected filter."
            }
          />
        ) : (
          <div className="space-y-3">
            {visibleFindings.map((finding) => (
              <ComparisonFindingCard
                key={finding.finding_id}
                finding={finding}
              />
            ))}
          </div>
        )}
      </Card>

      {/* C. Extracted Claims */}
      <Card
        title={`Extracted Claims (${result.claims.length})`}
        description="Atomic claims grounded in the retrieved passages before cross-document pairing"
      >
        {result.claims.length === 0 ? (
          <EmptyState
            icon={<FileSearch className="h-5 w-5" aria-hidden="true" />}
            title="No extracted claims"
            description="No grounded claims were extracted from the retrieved passages for the selected documents."
          />
        ) : (
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {result.claims.map((claim) => (
              <ClaimCard key={claim.claim_id} claim={claim} />
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
