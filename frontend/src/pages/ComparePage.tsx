import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
} from "react";
import { Link } from "react-router-dom";
import {
  FileText,
  GitCompareArrows,
  RefreshCw,
  Search,
  SlidersHorizontal,
  XCircle,
} from "lucide-react";
import { ComparisonResultsSection } from "@/components/compare/ComparisonResultsSection";
import { AppLayout } from "@/components/layout/AppLayout";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from "@/components/ui";
import { ApiClientError } from "@/services/apiClient";
import {
  compareDocuments,
  DEFAULT_COMPARE_CANDIDATE_PAIRS,
  DEFAULT_COMPARE_TOP_K_PER_DOC,
  formatComparisonError,
  MAX_COMPARE_CANDIDATE_K,
  MAX_COMPARE_CANDIDATE_PAIRS,
  MAX_COMPARE_DOCS,
  MAX_COMPARE_TOP_K_PER_DOC,
  MAX_COMPARE_TOTAL_PASSAGES,
  MAX_FOCUS_TOPIC_LENGTH,
  MIN_COMPARE_DOCS,
  MIN_COMPARE_TOTAL_PASSAGES,
} from "@/services/comparisonService";
import { listDocuments } from "@/services/documentService";
import type { DocumentCompareRequest, DocumentCompareResponse } from "@/types/comparison";
import type { DocumentSummary } from "@/types/document";

async function fetchAllCompletedDocuments(
  signal: AbortSignal,
): Promise<DocumentSummary[]> {
  const firstPage = await listDocuments({
    limit: 100,
    offset: 0,
    status: "completed",
    signal,
  });
  if (signal.aborted) {
    return [];
  }

  const collected = [...firstPage.items];
  let nextOffset = firstPage.items.length;
  while (collected.length < firstPage.total && nextOffset < firstPage.total) {
    const page = await listDocuments({
      limit: 100,
      offset: nextOffset,
      status: "completed",
      signal,
    });
    if (signal.aborted || page.items.length === 0) {
      break;
    }
    collected.push(...page.items);
    nextOffset += page.items.length;
  }

  return collected.filter((d) => d.status === "completed");
}

function parseBoundedIntInput(
  raw: string,
  label: string,
  min: number,
  max: number,
  required: boolean,
): { value?: number; error?: string } {
  const trimmed = raw.trim();
  if (!trimmed) {
    if (required) {
      return { error: `${label} must be an integer between ${min} and ${max}.` };
    }
    return { value: undefined };
  }
  if (!/^-?\d+$/.test(trimmed)) {
    return { error: `${label} must be an integer between ${min} and ${max}.` };
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed) || parsed < min || parsed > max) {
    return { error: `${label} must be between ${min} and ${max}.` };
  }
  return { value: parsed };
}

export function ComparePage() {
  // Accessible completed documents
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [isLoadingDocs, setIsLoadingDocs] = useState(true);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  // Multi-document selection (2–5)
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);

  // Comparison options
  const [focusTopic, setFocusTopic] = useState("");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [topKPerDocInput, setTopKPerDocInput] = useState(
    String(DEFAULT_COMPARE_TOP_K_PER_DOC),
  );
  const [candidateKInput, setCandidateKInput] = useState("");
  const [maxTotalPassagesInput, setMaxTotalPassagesInput] = useState("");
  const [maxCandidatePairsInput, setMaxCandidatePairsInput] = useState(
    String(DEFAULT_COMPARE_CANDIDATE_PAIRS),
  );

  // Comparison execution & result state
  const [isComparing, setIsComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [result, setResult] = useState<DocumentCompareResponse | null>(null);

  const compareAbortRef = useRef<AbortController | null>(null);
  const docsAbortRef = useRef<AbortController | null>(null);

  const applyCompletedDocuments = useCallback((completedOnly: DocumentSummary[]) => {
    setDocuments(completedOnly);
    setDocsError(null);
    setSelectedDocIds((prev) =>
      prev.filter((id) => completedOnly.some((doc) => doc.doc_id === id)),
    );
  }, []);

  const loadCompletedDocuments = useCallback(() => {
    docsAbortRef.current?.abort();
    const controller = new AbortController();
    docsAbortRef.current = controller;
    setIsLoadingDocs(true);
    setDocsError(null);

    void fetchAllCompletedDocuments(controller.signal)
      .then((completedOnly) => {
        if (!controller.signal.aborted) {
          applyCompletedDocuments(completedOnly);
        }
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          (err instanceof ApiClientError && err.message === "Request was cancelled.")
        ) {
          return;
        }
        setDocsError(
          err instanceof Error ? err.message : "Failed to load completed documents.",
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoadingDocs(false);
        }
      });
  }, [applyCompletedDocuments]);

  useEffect(() => {
    const controller = new AbortController();
    docsAbortRef.current = controller;

    void fetchAllCompletedDocuments(controller.signal)
      .then((completedOnly) => {
        if (!controller.signal.aborted) {
          applyCompletedDocuments(completedOnly);
        }
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          (err instanceof ApiClientError && err.message === "Request was cancelled.")
        ) {
          return;
        }
        setDocsError(
          err instanceof Error ? err.message : "Failed to load completed documents.",
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoadingDocs(false);
        }
      });

    return () => {
      controller.abort();
      docsAbortRef.current?.abort();
      compareAbortRef.current?.abort();
    };
  }, [applyCompletedDocuments]);

  const filteredDocuments = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    if (!query) {
      return documents;
    }
    return documents.filter(
      (doc) =>
        doc.title.toLowerCase().includes(query) ||
        doc.doc_id.toLowerCase().includes(query) ||
        doc.filename.toLowerCase().includes(query),
    );
  }, [documents, searchQuery]);

  const selectionTooSmall = selectedDocIds.length < MIN_COMPARE_DOCS;
  const selectionAtMax = selectedDocIds.length >= MAX_COMPARE_DOCS;

  const toggleDocument = (docId: string) => {
    if (isComparing) {
      return;
    }
    setCompareError(null);
    setSelectedDocIds((prev) => {
      if (prev.includes(docId)) {
        return prev.filter((id) => id !== docId);
      }
      if (prev.length >= MAX_COMPARE_DOCS) {
        return prev;
      }
      return [...prev, docId];
    });
  };

  const handleCancelComparison = () => {
    compareAbortRef.current?.abort();
    compareAbortRef.current = null;
    setIsComparing(false);
  };

  const handleClearResults = () => {
    handleCancelComparison();
    setResult(null);
    setCompareError(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (isComparing) {
      return;
    }

    if (
      selectedDocIds.length < MIN_COMPARE_DOCS ||
      selectedDocIds.length > MAX_COMPARE_DOCS
    ) {
      setCompareError(
        `Select between ${MIN_COMPARE_DOCS} and ${MAX_COMPARE_DOCS} completed documents to compare.`,
      );
      return;
    }

    const trimmedTopic = focusTopic.trim();
    if (trimmedTopic.length > MAX_FOCUS_TOPIC_LENGTH) {
      setCompareError(
        `Focus topic must not exceed ${MAX_FOCUS_TOPIC_LENGTH} characters.`,
      );
      return;
    }

    const topKCheck = parseBoundedIntInput(
      topKPerDocInput,
      "Passages per document",
      1,
      MAX_COMPARE_TOP_K_PER_DOC,
      true,
    );
    if (topKCheck.error) {
      setCompareError(topKCheck.error);
      return;
    }

    const candidateKCheck = parseBoundedIntInput(
      candidateKInput,
      "Candidate pool size",
      1,
      MAX_COMPARE_CANDIDATE_K,
      false,
    );
    if (candidateKCheck.error) {
      setCompareError(candidateKCheck.error);
      return;
    }

    const maxTotalCheck = parseBoundedIntInput(
      maxTotalPassagesInput,
      "Max total passages",
      MIN_COMPARE_TOTAL_PASSAGES,
      MAX_COMPARE_TOTAL_PASSAGES,
      false,
    );
    if (maxTotalCheck.error) {
      setCompareError(maxTotalCheck.error);
      return;
    }
    if (
      maxTotalCheck.value !== undefined &&
      maxTotalCheck.value < selectedDocIds.length
    ) {
      setCompareError(
        `Max total passages (${maxTotalCheck.value}) must be at least the number of selected documents (${selectedDocIds.length}).`,
      );
      return;
    }

    const pairsCheck = parseBoundedIntInput(
      maxCandidatePairsInput,
      "Max candidate pairs",
      1,
      MAX_COMPARE_CANDIDATE_PAIRS,
      true,
    );
    if (pairsCheck.error) {
      setCompareError(pairsCheck.error);
      return;
    }

    const payload: DocumentCompareRequest = {
      doc_ids: selectedDocIds,
      focus_topic: trimmedTopic || null,
      top_k_per_doc: topKCheck.value,
      candidate_k: candidateKCheck.value ?? null,
      max_total_passages: maxTotalCheck.value ?? null,
      max_candidate_pairs: pairsCheck.value,
    };

    compareAbortRef.current?.abort();
    const controller = new AbortController();
    compareAbortRef.current = controller;

    setIsComparing(true);
    setCompareError(null);

    try {
      const response = await compareDocuments(payload, {
        signal: controller.signal,
      });
      if (controller.signal.aborted) {
        return;
      }
      setResult(response);
    } catch (err) {
      if (
        controller.signal.aborted ||
        (err instanceof ApiClientError && err.message === "Request was cancelled.")
      ) {
        return;
      }
      setCompareError(formatComparisonError(err));
    } finally {
      if (!controller.signal.aborted) {
        setIsComparing(false);
        compareAbortRef.current = null;
      }
    }
  };

  return (
    <AppLayout
      title="Compare Documents"
      subtitle="Select 2–5 completed research papers for cross-document claim extraction and citation-verified contradiction analysis"
    >
      <div className="space-y-6">
        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-6">
          <Card
            title="Select Documents (2–5)"
            description="Only completed documents you own or shared benchmark papers can be compared."
            action={
              <div className="flex items-center gap-2">
                <Badge tone={selectionTooSmall ? "neutral" : "info"}>
                  Selected: {selectedDocIds.length} / {MAX_COMPARE_DOCS}
                </Badge>
                {selectedDocIds.length > 0 && (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={isComparing}
                    onClick={() => setSelectedDocIds([])}
                  >
                    Clear selection
                  </Button>
                )}
                <Button
                  variant="outline"
                  size="sm"
                  disabled={isLoadingDocs || isComparing}
                  onClick={loadCompletedDocuments}
                  leftIcon={
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  }
                >
                  Refresh
                </Button>
              </div>
            }
          >
            {isLoadingDocs ? (
              <LoadingState mode="skeleton" label="Loading completed documents…" rows={4} />
            ) : docsError ? (
              <ErrorBanner
                title="Failed to load documents"
                message={docsError}
                onRetry={loadCompletedDocuments}
              />
            ) : documents.length === 0 ? (
              <EmptyState
                icon={<FileText className="h-5 w-5" aria-hidden="true" />}
                title="No completed documents available"
                description="Upload and complete ingestion for at least two research PDFs before running a multi-document comparison."
                action={
                  <Link
                    to="/documents"
                    className="inline-flex h-8 items-center justify-center rounded-md bg-indigo-600 px-3 text-xs font-medium text-white hover:bg-indigo-700"
                  >
                    Go to Documents
                  </Link>
                }
              />
            ) : (
              <div className="space-y-3">
                <div className="relative">
                  <Search
                    className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter completed documents by title or doc_id…"
                    aria-label="Filter completed documents"
                    className="h-9 w-full rounded-md border border-slate-300 bg-white pl-9 pr-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                  />
                </div>

                {selectionAtMax && (
                  <p className="text-xs font-medium text-amber-700">
                    Maximum {MAX_COMPARE_DOCS} documents selected. Uncheck a document
                    to choose a different one.
                  </p>
                )}

                {filteredDocuments.length === 0 ? (
                  <EmptyState
                    icon={<Search className="h-5 w-5" aria-hidden="true" />}
                    title="No matching completed documents"
                    description="Adjust your search query to locate uploaded or shared papers."
                  />
                ) : (
                  <div className="grid max-h-80 grid-cols-1 gap-2.5 overflow-y-auto pr-1 md:grid-cols-2">
                    {filteredDocuments.map((doc) => {
                      const isSelected = selectedDocIds.includes(doc.doc_id);
                      const disabled =
                        isComparing || (!isSelected && selectionAtMax);

                      return (
                        <label
                          key={doc.doc_id}
                          className={`flex cursor-pointer items-start gap-3 rounded-md border p-3 transition-colors ${
                            isSelected
                              ? "border-indigo-400 bg-indigo-50/70"
                              : disabled
                                ? "cursor-not-allowed border-slate-200 bg-slate-50 opacity-60"
                                : "border-slate-200 bg-white hover:border-indigo-300"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={isSelected}
                            disabled={disabled}
                            onChange={() => toggleDocument(doc.doc_id)}
                            aria-label={`Select ${doc.title}`}
                            className="mt-0.5 h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-start justify-between gap-2">
                              <span className="truncate text-xs font-semibold text-slate-900">
                                {doc.title}
                              </span>
                              {doc.is_shared && (
                                <Badge tone="info" className="shrink-0">
                                  Shared
                                </Badge>
                              )}
                            </div>
                            <p className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                              {doc.doc_id}
                            </p>
                            <p className="mt-1 text-[11px] text-slate-500">
                              {doc.page_count} pages · {doc.chunk_count} chunks
                            </p>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </Card>

          <Card
            title="Comparison Options"
            description="Optionally focus extraction around a specific research metric, method, or question."
            action={
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowAdvanced((prev) => !prev)}
                leftIcon={
                  <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                }
              >
                {showAdvanced ? "Hide advanced" : "Advanced options"}
              </Button>
            }
          >
            <div className="space-y-4">
              <div>
                <label
                  htmlFor="compare-focus-topic"
                  className="block text-xs font-medium text-slate-700"
                >
                  Focus topic (optional)
                </label>
                <input
                  id="compare-focus-topic"
                  type="text"
                  maxLength={MAX_FOCUS_TOPIC_LENGTH}
                  value={focusTopic}
                  disabled={isComparing}
                  onChange={(e) => setFocusTopic(e.target.value)}
                  placeholder="e.g., SQuAD F1 accuracy, training latency, or attention heads"
                  className="mt-1 h-9 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                />
                <p className="mt-1 text-[11px] text-slate-500">
                  Leave blank to run a general methodology and results comparison (max{" "}
                  {MAX_FOCUS_TOPIC_LENGTH} characters).
                </p>
              </div>

              {showAdvanced && (
                <div className="grid grid-cols-1 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div>
                    <label
                      htmlFor="compare-top-k"
                      className="block text-xs font-medium text-slate-700"
                    >
                      Passages per doc (1–{MAX_COMPARE_TOP_K_PER_DOC})
                    </label>
                    <input
                      id="compare-top-k"
                      type="number"
                      min={1}
                      max={MAX_COMPARE_TOP_K_PER_DOC}
                      value={topKPerDocInput}
                      disabled={isComparing}
                      onChange={(e) => setTopKPerDocInput(e.target.value)}
                      className="mt-1 h-9 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="compare-candidate-k"
                      className="block text-xs font-medium text-slate-700"
                    >
                      Candidate pool size (1–{MAX_COMPARE_CANDIDATE_K})
                    </label>
                    <input
                      id="compare-candidate-k"
                      type="number"
                      min={1}
                      max={MAX_COMPARE_CANDIDATE_K}
                      value={candidateKInput}
                      disabled={isComparing}
                      placeholder="Default (20)"
                      onChange={(e) => setCandidateKInput(e.target.value)}
                      className="mt-1 h-9 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="compare-max-passages"
                      className="block text-xs font-medium text-slate-700"
                    >
                      Max total passages ({MIN_COMPARE_TOTAL_PASSAGES}–
                      {MAX_COMPARE_TOTAL_PASSAGES})
                    </label>
                    <input
                      id="compare-max-passages"
                      type="number"
                      min={MIN_COMPARE_TOTAL_PASSAGES}
                      max={MAX_COMPARE_TOTAL_PASSAGES}
                      value={maxTotalPassagesInput}
                      disabled={isComparing}
                      placeholder="Backend default"
                      onChange={(e) => setMaxTotalPassagesInput(e.target.value)}
                      className="mt-1 h-9 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="compare-max-pairs"
                      className="block text-xs font-medium text-slate-700"
                    >
                      Max candidate pairs (1–{MAX_COMPARE_CANDIDATE_PAIRS})
                    </label>
                    <input
                      id="compare-max-pairs"
                      type="number"
                      min={1}
                      max={MAX_COMPARE_CANDIDATE_PAIRS}
                      value={maxCandidatePairsInput}
                      disabled={isComparing}
                      onChange={(e) => setMaxCandidatePairsInput(e.target.value)}
                      className="mt-1 h-9 w-full rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                    />
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3">
                <p className="text-xs text-slate-500">
                  {selectionTooSmall
                    ? `Select at least ${MIN_COMPARE_DOCS} completed documents to run a comparison.`
                    : `Ready to compare ${selectedDocIds.length} selected documents.`}
                </p>

                <div className="flex items-center gap-2">
                  {result && !isComparing && (
                    <Button
                      variant="outline"
                      onClick={handleClearResults}
                    >
                      Clear results
                    </Button>
                  )}
                  <Button
                    type="submit"
                    loading={isComparing}
                    disabled={selectionTooSmall || isLoadingDocs}
                    leftIcon={
                      <GitCompareArrows className="h-4 w-4" aria-hidden="true" />
                    }
                  >
                    {isComparing ? "Comparing documents…" : "Compare documents"}
                  </Button>
                </div>
              </div>
            </div>
          </Card>
        </form>

        {isComparing && (
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <LoadingState
                label="Retrieving balanced evidence, extracting claims, detecting contradictions, and verifying provenance…"
                className="py-2"
              />
              <Button
                variant="outline"
                size="sm"
                onClick={handleCancelComparison}
                leftIcon={<XCircle className="h-3.5 w-3.5" aria-hidden="true" />}
              >
                Cancel
              </Button>
            </div>
          </Card>
        )}

        {compareError && (
          <ErrorBanner
            title="Comparison failed"
            message={compareError}
            onDismiss={() => setCompareError(null)}
          />
        )}

        {result && !isComparing && (
          <ComparisonResultsSection
            result={result}
            onClearResults={handleClearResults}
          />
        )}
      </div>
    </AppLayout>
  );
}
