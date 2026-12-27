import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { CitationCard } from "@/components/chat/CitationCard";
import type { MessageCitation } from "@/types/conversation";

const LONG_EXCERPT =
  "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions across the sequence, avoiding averaging effects of single attention heads in Transformer architectures.";

const BASE_CITATION: MessageCitation = {
  id: "cit-1",
  citation_number: 1,
  chunk_id: "attention_is_all_you_need_p0005_c0001_abcd1234",
  doc_id: "attention_is_all_you_need",
  document_title: "Attention Is All You Need",
  page: 5,
  excerpt: LONG_EXCERPT,
  created_at: "2026-12-27T10:00:00Z",
};

describe("CitationCard", () => {
  it("renders citation number, paper title, page, doc/chunk metadata, and truncated/expandable excerpt", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();

    render(<CitationCard citation={BASE_CITATION} onSelect={onSelect} />);

    expect(screen.getByText("[1]")).toBeInTheDocument();
    expect(screen.getByText("Attention Is All You Need")).toBeInTheDocument();
    expect(screen.getByText("Page 5")).toBeInTheDocument();
    expect(screen.getByText("attention_is_all_you_need")).toBeInTheDocument();
    expect(
      screen.getByText("attention_is_all_you_need_p0005_c0001_abcd1234"),
    ).toBeInTheDocument();

    // Long excerpt starts truncated
    expect(screen.queryByText(LONG_EXCERPT)).not.toBeInTheDocument();

    // Clicking expand reveals full excerpt without selecting the card prematurely
    await user.click(screen.getByRole("button", { name: /show full excerpt/i }));
    expect(screen.getByText(LONG_EXCERPT)).toBeInTheDocument();
    expect(onSelect).not.toHaveBeenCalled();

    // Clicking Show less collapses back
    await user.click(screen.getByRole("button", { name: /show less/i }));
    expect(screen.queryByText(LONG_EXCERPT)).not.toBeInTheDocument();

    // Clicking the card opens inspector
    await user.click(
      screen.getByRole("button", {
        name: /inspect citation \[1\] from Attention Is All You Need/i,
      }),
    );
    expect(onSelect).toHaveBeenCalledWith(BASE_CITATION);
  });

  it("supports keyboard activation and handles null excerpt gracefully", () => {
    const onSelect = vi.fn();
    const legacyCitation: MessageCitation = {
      ...BASE_CITATION,
      citation_number: null,
      excerpt: null,
    };

    render(<CitationCard citation={legacyCitation} onSelect={onSelect} />);

    expect(screen.getByText("[?]")).toBeInTheDocument();
    expect(
      screen.getByText("Excerpt unavailable for this citation."),
    ).toBeInTheDocument();

    const card = screen.getByRole("button", {
      name: /inspect citation \[\?\]/i,
    });
    fireEvent.keyDown(card, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith(legacyCitation);
  });
});
