export type ClaimPolarity = "positive" | "negative" | "neutral" | "mixed";

export type ComparisonOutcome =
  | "contradiction"
  | "no_contradiction"
  | "incomparable"
  | "uncertain"
  | "insufficient_evidence";

export type ContradictionCategory =
  | "opposite_numerical"
  | "opposite_directional"
  | "conflicting_method_property"
  | "incompatible_conclusion";

export type ConfidenceLevel = "high" | "medium" | "low";

export type ComparisonVerificationStatus =
  | "verified"
  | "partially_verified"
  | "rejected"
  | "not_applicable";

export interface DocumentCompareRequest {
  doc_ids: string[];
  focus_topic?: string | null;
  top_k_per_doc?: number;
  candidate_k?: number | null;
  max_total_passages?: number | null;
  max_candidate_pairs?: number;
}

export interface ComparedDocumentSummary {
  doc_id: string;
  title: string;
  page_count: number;
  is_shared: boolean;
  retrieved_passage_count: number;
  extracted_claim_count: number;
  has_sufficient_evidence: boolean;
}

export interface ComparisonExtractedClaim {
  claim_id: string;
  doc_id: string;
  document_title: string;
  chunk_id: string;
  page: number;
  claim_text: string;
  topic: string;
  metric?: string | null;
  dataset?: string | null;
  setting?: string | null;
  reported_value?: string | null;
  polarity?: ClaimPolarity | null;
  evidence_span?: string | null;
  source_excerpt: string;
}

export interface ComparisonFinding {
  finding_id: string;
  outcome: ComparisonOutcome;
  category?: ContradictionCategory | null;
  claim_a_id: string;
  doc_a_id: string;
  doc_a_title: string;
  chunk_a_id: string;
  page_a: number;
  claim_a_text: string;
  source_excerpt_a: string;
  evidence_span_a?: string | null;
  claim_b_id: string;
  doc_b_id: string;
  doc_b_title: string;
  chunk_b_id: string;
  page_b: number;
  claim_b_text: string;
  source_excerpt_b: string;
  evidence_span_b?: string | null;
  explanation: string;
  setting_differences?: string | null;
  confidence: ConfidenceLevel;
  uncertainty_reason?: string | null;
}

export interface ComparisonCounts {
  selected_document_count: number;
  total_passages_retrieved: number;
  raw_extracted_claim_count: number;
  extracted_claim_count: number;
  claim_rejection_count: number;
  comparable_pair_count: number;
  incomparable_pair_count: number;
  excluded_same_doc_count: number;
  excluded_same_chunk_count: number;
  insufficient_evidence_pair_count: number;
  skipped_over_cap_count: number;
  verified_finding_count: number;
  rejected_finding_count: number;
  contradiction_count: number;
  no_contradiction_count: number;
  incomparable_count: number;
  uncertain_count: number;
  insufficient_evidence_count: number;
}

export interface DocumentCompareResponse {
  comparison_id: string;
  focus_topic?: string | null;
  selected_doc_ids: string[];
  documents: ComparedDocumentSummary[];
  per_doc_passage_counts: Record<string, number>;
  coverage_warnings: string[];
  claims: ComparisonExtractedClaim[];
  findings: ComparisonFinding[];
  counts: ComparisonCounts;
  abstained: boolean;
  abstention_reason?: string | null;
  verification_status: ComparisonVerificationStatus;
  verification_is_valid: boolean;
  semantic_faithfulness_checked: boolean;
  verification_limitations: string;
  rejection_reasons: string[];
}
