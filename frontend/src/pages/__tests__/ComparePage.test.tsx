import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ComparePage } from "@/pages/ComparePage";
import { ApiClientError } from "@/services/apiClient";
import * as apiClient from "@/services/apiClient";
import * as comparisonService from "@/services/comparisonService";
import * as documentService from "@/services/documentService";
import * as healthService from "@/services/healthService";
import type { DocumentCompareResponse } from "@/types/comparison";
import type { DocumentSummary } from "@/types/document";

function makeCompletedDoc(
  id: string,
  title: string,
  isShared = false,
): DocumentSummary {
  return {
    doc_id: id,
    title,
    filename: `${id}.pdf`,
    page_count: 10,
    status: "completed",
    is_shared: isShared,
    chunk_count: 24,
    created_at: "2026-12-30T10:00:00Z",
  };
}

const SIX_COMPLETED_DOCS: DocumentSummary[] = [
  makeCompletedDoc("doc_alpha", "Alpha Transformer Study", false),
  makeCompletedDoc("doc_beta", "Beta Replication Study", false),
  makeCompletedDoc("doc_shared", "Shared Benchmark Paper", true),
  makeCompletedDoc("doc_gamma", "Gamma Scaling Analysis", false),
  makeCompletedDoc("doc_delta", "Delta Sparse Attention", false),
  makeCompletedDoc("doc_epsilon", "Epsilon Quantization Study", false),
];

function makeSampleResponse(
  overrides: Partial<DocumentCompareResponse> = {},
): DocumentCompareResponse {
  return {
    comparison_id: "comp-1234-5678",
    focus_topic: "SQuAD F1 accuracy",
    selected_doc_ids: ["doc_alpha", "doc_beta", "doc_shared"],
    documents: [
      {
        doc_id: "doc_alpha",
        title: "Alpha Transformer Study",
        page_count: 10,
        is_shared: false,
        retrieved_passage_count: 4,
        extracted_claim_count: 2,
        has_sufficient_evidence: true,
      },
      {
        doc_id: "doc_beta",
        title: "Beta Replication Study",
        page_count: 12,
        is_shared: false,
        retrieved_passage_count: 3,
        extracted_claim_count: 1,
        has_sufficient_evidence: true,
      },
      {
        doc_id: "doc_shared",
        title: "Shared Benchmark Paper",
        page_count: 8,
        is_shared: true,
        retrieved_passage_count: 0,
        extracted_claim_count: 0,
        has_sufficient_evidence: false,
      },
    ],
    per_doc_passage_counts: {
      doc_alpha: 4,
      doc_beta: 3,
      doc_shared: 0,
    },
    coverage_warnings: [
      "Document 'Shared Benchmark Paper' (doc_shared) returned 0 retrieved passages; comparison coverage for this document is incomplete.",
    ],
    claims: [
      {
        claim_id: "doc_alpha_p0002_c0001::claim_1",
        doc_id: "doc_alpha",
        document_title: "Alpha Transformer Study",
        chunk_id: "doc_alpha_p0002_c0001",
        page: 2,
        claim_text: "Alpha reached 88.4 F1 on SQuAD dev.",
        topic: "SQuAD F1",
        metric: "F1",
        dataset: "SQuAD",
        setting: "dev split",
        reported_value: "88.4",
        polarity: "positive",
        evidence_span: "reached 88.4 F1 on SQuAD",
        source_excerpt: "Alpha model reached 88.4 F1 on SQuAD dev split.",
      },
    ],
    findings: [
      {
        finding_id: "cmp::contra-1",
        outcome: "contradiction",
        category: "opposite_numerical",
        claim_a_id: "ca1",
        doc_a_id: "doc_alpha",
        doc_a_title: "Alpha Transformer Study",
        chunk_a_id: "ca_chunk",
        page_a: 2,
        claim_a_text: "Alpha achieved 88.4 F1 on SQuAD.",
        source_excerpt_a: "Alpha achieved 88.4 F1 on SQuAD.",
        evidence_span_a: "achieved 88.4 F1",
        claim_b_id: "cb1",
        doc_b_id: "doc_beta",
        doc_b_title: "Beta Replication Study",
        chunk_b_id: "cb_chunk",
        page_b: 5,
        claim_b_text: "Alpha scored 74.1 F1 on SQuAD.",
        source_excerpt_b: "Beta replication found Alpha scored 74.1 F1 on SQuAD.",
        evidence_span_b: "scored 74.1 F1",
        explanation: "Alpha reports 88.4 F1 while Beta reports 74.1 F1 under the same split.",
        confidence: "high",
      },
      {
        finding_id: "cmp::agree-1",
        outcome: "no_contradiction",
        category: null,
        claim_a_id: "ca2",
        doc_a_id: "doc_alpha",
        doc_a_title: "Alpha Transformer Study",
        chunk_a_id: "ca_chunk2",
        page_a: 3,
        claim_a_text: "Uses 8 attention heads.",
        source_excerpt_a: "The model uses 8 attention heads.",
        claim_b_id: "cb2",
        doc_b_id: "doc_beta",
        doc_b_title: "Beta Replication Study",
        chunk_b_id: "cb_chunk2",
        page_b: 6,
        claim_b_text: "Configured with 8 attention heads.",
        source_excerpt_b: "We configured the model with 8 attention heads.",
        explanation: "Both papers specify 8 attention heads.",
        confidence: "high",
      },
      {
        finding_id: "cmp::incomp-1",
        outcome: "incomparable",
        category: null,
        claim_a_id: "ca3",
        doc_a_id: "doc_alpha",
        doc_a_title: "Alpha Transformer Study",
        chunk_a_id: "ca_chunk3",
        page_a: 4,
        claim_a_text: "Latency was 12 ms on batch 1.",
        source_excerpt_a: "Latency was 12 ms on batch 1.",
        claim_b_id: "cb3",
        doc_b_id: "doc_beta",
        doc_b_title: "Beta Replication Study",
        chunk_b_id: "cb_chunk3",
        page_b: 7,
        claim_b_text: "Accuracy was 81% on MNLI.",
        source_excerpt_b: "Accuracy was 81% on MNLI.",
        explanation: "Metrics and datasets differ.",
        setting_differences: "Metric latency vs accuracy; batch 1 vs MNLI.",
        confidence: "high",
      },
      {
        finding_id: "cmp::uncert-1",
        outcome: "uncertain",
        category: null,
        claim_a_id: "ca4",
        doc_a_id: "doc_alpha",
        doc_a_title: "Alpha Transformer Study",
        chunk_a_id: "ca_chunk4",
        page_a: 9,
        claim_a_text: "Converged with cosine schedule.",
        source_excerpt_a: "Converged with cosine schedule.",
        claim_b_id: "cb4",
        doc_b_id: "doc_beta",
        doc_b_title: "Beta Replication Study",
        chunk_b_id: "cb_chunk4",
        page_b: 8,
        claim_b_text: "Converged slowly under default decay.",
        source_excerpt_b: "Converged slowly under default decay.",
        explanation: "Learning rate hyperparameters are not directly specified in Beta.",
        confidence: "low",
        uncertainty_reason: "Beta omits exact decay schedule.",
      },
    ],
    counts: {
      selected_document_count: 3,
      total_passages_retrieved: 7,
      raw_extracted_claim_count: 3,
      extracted_claim_count: 1,
      claim_rejection_count: 0,
      comparable_pair_count: 3,
      incomparable_pair_count: 1,
      excluded_same_doc_count: 1,
      excluded_same_chunk_count: 0,
      insufficient_evidence_pair_count: 0,
      skipped_over_cap_count: 0,
      verified_finding_count: 4,
      rejected_finding_count: 0,
      contradiction_count: 1,
      no_contradiction_count: 1,
      incomparable_count: 1,
      uncertain_count: 1,
      insufficient_evidence_count: 0,
    },
    abstained: false,
    abstention_reason: null,
    verification_status: "verified",
    verification_is_valid: true,
    semantic_faithfulness_checked: false,
    verification_limitations:
      "Citation verification confirms structural validity and alignment with retrieved source passages only; it does not verify semantic entailment or claim faithfulness.",
    rejection_reasons: [],
    ...overrides,
  };
}

function renderComparePage() {
  return render(
    <MemoryRouter initialEntries={["/compare"]}>
      <ComparePage />
    </MemoryRouter>,
  );
}

describe("ComparePage", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: SIX_COMPLETED_DOCS,
      total: SIX_COMPLETED_DOCS.length,
      limit: 100,
      offset: 0,
    });
  });

  it("enforces 2–5 document selection limits, shows shared badges, and blocks invalid counts", async () => {
    const user = userEvent.setup();
    renderComparePage();

    expect(await screen.findByText("Alpha Transformer Study")).toBeInTheDocument();
    expect(screen.getByText("Shared")).toBeInTheDocument();

    const submitButton = screen.getByRole("button", { name: /compare documents/i });
    expect(submitButton).toBeDisabled();

    // Select 1 document -> still disabled
    await user.click(screen.getByLabelText("Select Alpha Transformer Study"));
    expect(screen.getByText("Selected: 1 / 5")).toBeInTheDocument();
    expect(submitButton).toBeDisabled();

    // Select 2nd document -> enabled
    await user.click(screen.getByLabelText("Select Beta Replication Study"));
    expect(screen.getByText("Selected: 2 / 5")).toBeInTheDocument();
    expect(submitButton).toBeEnabled();

    // Select up to 5 documents -> 6th checkbox becomes disabled
    await user.click(screen.getByLabelText("Select Shared Benchmark Paper"));
    await user.click(screen.getByLabelText("Select Gamma Scaling Analysis"));
    await user.click(screen.getByLabelText("Select Delta Sparse Attention"));
    expect(screen.getByText("Selected: 5 / 5")).toBeInTheDocument();
    expect(
      screen.getByLabelText("Select Epsilon Quantization Study"),
    ).toBeDisabled();
    expect(
      screen.getByText(/maximum 5 documents selected/i),
    ).toBeInTheDocument();

    // Invalid max_total_passages (< selected docs) is rejected client-side without API call
    const compareSpy = vi.spyOn(comparisonService, "compareDocuments");
    await user.click(screen.getByRole("button", { name: /advanced options/i }));
    await user.type(screen.getByLabelText(/max total passages/i), "3");
    await user.click(submitButton);

    expect(
      await screen.findByText(/max total passages \(3\) must be at least the number of selected documents \(5\)/i),
    ).toBeInTheDocument();
    expect(compareSpy).not.toHaveBeenCalled();
  });

  it("shows loading state while comparing and renders overview, coverage, claims, grouped findings, and verification status", async () => {
    const user = userEvent.setup();
    let resolveCompare!: (value: DocumentCompareResponse) => void;
    const compareSpy = vi
      .spyOn(comparisonService, "compareDocuments")
      .mockImplementation(
        () =>
          new Promise((resolve) => {
            resolveCompare = resolve;
          }),
      );

    renderComparePage();
    await screen.findByText("Alpha Transformer Study");

    await user.click(screen.getByLabelText("Select Alpha Transformer Study"));
    await user.click(screen.getByLabelText("Select Beta Replication Study"));
    await user.click(screen.getByLabelText("Select Shared Benchmark Paper"));
    await user.type(
      screen.getByLabelText(/focus topic/i),
      "  SQuAD F1 accuracy  ",
    );

    await user.click(screen.getByRole("button", { name: /compare documents/i }));

    expect(
      await screen.findByText(/retrieving balanced evidence, extracting claims/i),
    ).toBeInTheDocument();
    expect(compareSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        doc_ids: ["doc_alpha", "doc_beta", "doc_shared"],
        focus_topic: "SQuAD F1 accuracy",
        top_k_per_doc: 4,
        max_candidate_pairs: 20,
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );

    resolveCompare(makeSampleResponse());

    expect(await screen.findByText("Comparison Overview")).toBeInTheDocument();
    expect(screen.getByText(/comp-1234-5678/)).toBeInTheDocument();
    expect(screen.getByText("Citation provenance verified")).toBeInTheDocument();
    expect(
      screen.getByText(/semantic entailment was not verified/i),
    ).toBeInTheDocument();

    // Document coverage warnings and per-doc sufficiency
    expect(screen.getByText("Document Coverage")).toBeInTheDocument();
    expect(
      screen.getByText(/returned 0 retrieved passages/i),
    ).toBeInTheDocument();
    expect(screen.getAllByText("Sufficient evidence").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Insufficient evidence")).toBeInTheDocument();

    // Extracted claims & findings across distinct categories
    expect(screen.getByText("Extracted Claims (1)")).toBeInTheDocument();
    expect(screen.getByText("Alpha reached 88.4 F1 on SQuAD dev.")).toBeInTheDocument();
    expect(screen.getByText("Contradictions (1)")).toBeInTheDocument();
    expect(screen.getByText("Agreements / No Contradiction (1)")).toBeInTheDocument();
    expect(screen.getByText("Incomparable Claims (1)")).toBeInTheDocument();
    expect(screen.getByText("Uncertain Findings (1)")).toBeInTheDocument();
    expect(screen.getByText(/Beta omits exact decay schedule/i)).toBeInTheDocument();

    // Filter tabs isolate a single outcome category cleanly
    const tablist = screen.getByRole("tablist", {
      name: /filter comparison findings by outcome/i,
    });
    await user.click(within(tablist).getByRole("tab", { name: /^contradiction\s*1$/i }));
    expect(
      screen.getByText(/Alpha reports 88.4 F1 while Beta reports 74.1 F1/i),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("Both papers specify 8 attention heads."),
    ).not.toBeInTheDocument();

    // Clearing results resets view cleanly
    await user.click(screen.getByRole("button", { name: /new comparison/i }));
    expect(screen.queryByText("Comparison Overview")).not.toBeInTheDocument();
  });

  it("renders partially_verified, rejected, and abstained states faithfully without hiding rejection details", async () => {
    const user = userEvent.setup();
    const compareSpy = vi.spyOn(comparisonService, "compareDocuments");

    // 1) Partially verified state
    compareSpy.mockResolvedValueOnce(
      makeSampleResponse({
        verification_status: "partially_verified",
        verification_is_valid: false,
        findings: [makeSampleResponse().findings[0]],
        counts: {
          ...makeSampleResponse().counts,
          verified_finding_count: 1,
          rejected_finding_count: 2,
          contradiction_count: 1,
          no_contradiction_count: 0,
          incomparable_count: 0,
          uncertain_count: 0,
        },
        rejection_reasons: [
          "finding[1]: side A page_a 99 mismatches trusted claim page 2.",
        ],
      }),
    );

    renderComparePage();
    await screen.findByText("Alpha Transformer Study");
    await user.click(screen.getByLabelText("Select Alpha Transformer Study"));
    await user.click(screen.getByLabelText("Select Beta Replication Study"));
    await user.click(screen.getByRole("button", { name: /compare documents/i }));

    expect(
      await screen.findByText("Partially verified findings"),
    ).toBeInTheDocument();
    expect(screen.getByText("partially_verified")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /view rejection reasons/i }));
    expect(screen.getByText(/side A page_a 99 mismatches/i)).toBeInTheDocument();

    // 2) Rejected + abstained state
    compareSpy.mockResolvedValueOnce(
      makeSampleResponse({
        findings: [],
        counts: {
          ...makeSampleResponse().counts,
          verified_finding_count: 0,
          rejected_finding_count: 1,
          contradiction_count: 0,
          no_contradiction_count: 0,
          incomparable_count: 0,
          uncertain_count: 0,
        },
        abstained: true,
        abstention_reason:
          "All comparison findings failed structured provenance verification and were withheld.",
        verification_status: "rejected",
        verification_is_valid: false,
        rejection_reasons: ["finding[0]: fabricated claim reference."],
      }),
    );

    await user.click(screen.getByRole("button", { name: /compare documents/i }));
    expect(await screen.findByText("Verification rejected")).toBeInTheDocument();
    expect(
      screen.getByText("Abstention / Conservative Output Notice"),
    ).toBeInTheDocument();
    expect(
      screen.getAllByText(/withheld/i).length,
    ).toBeGreaterThanOrEqual(1);
  });

  it("handles document-fetch errors, empty documents, and HTTP comparison errors safely", async () => {
    const user = userEvent.setup();

    // Empty documents state
    vi.spyOn(documentService, "listDocuments").mockResolvedValueOnce({
      items: [],
      total: 0,
      limit: 100,
      offset: 0,
    });
    const emptyRender = renderComparePage();
    expect(
      await screen.findByText("No completed documents available"),
    ).toBeInTheDocument();
    emptyRender.unmount();

    // Document fetch error with retry
    vi.spyOn(documentService, "listDocuments")
      .mockRejectedValueOnce(new Error("Database offline"))
      .mockResolvedValueOnce({
        items: SIX_COMPLETED_DOCS,
        total: SIX_COMPLETED_DOCS.length,
        limit: 100,
        offset: 0,
      });

    renderComparePage();
    expect(await screen.findByText("Database offline")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /^retry$/i }));
    expect(await screen.findByText("Alpha Transformer Study")).toBeInTheDocument();

    // API failure (HTTP 503) shows sanitized error banner
    vi.spyOn(comparisonService, "compareDocuments").mockRejectedValueOnce(
      new ApiClientError("Backend service is temporarily unavailable.", {
        status: 503,
        detail: "Language model service is temporarily busy.",
      }),
    );
    await user.click(screen.getByLabelText("Select Alpha Transformer Study"));
    await user.click(screen.getByLabelText("Select Beta Replication Study"));
    await user.click(screen.getByRole("button", { name: /compare documents/i }));

    expect(
      await screen.findByText(/comparison service is temporarily busy or unavailable/i),
    ).toBeInTheDocument();
  });

  it("uses 120s timeout when calling POST /documents/compare through apiClient", async () => {
    const postSpy = vi
      .spyOn(apiClient, "apiPost")
      .mockResolvedValue(makeSampleResponse({ findings: [], verification_status: "not_applicable", counts: { ...makeSampleResponse().counts, verified_finding_count: 0, contradiction_count: 0, no_contradiction_count: 0, incomparable_count: 0, uncertain_count: 0 } }));

    await comparisonService.compareDocuments({
      doc_ids: ["doc_alpha", "doc_beta"],
      focus_topic: "  Metrics  ",
      top_k_per_doc: 4,
    });

    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledWith(
        "/documents/compare",
        {
          doc_ids: ["doc_alpha", "doc_beta"],
          focus_topic: "Metrics",
          top_k_per_doc: 4,
        },
        expect.objectContaining({ timeoutMs: 120_000 }),
      );
    });
  });
});
