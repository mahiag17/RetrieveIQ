import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CitationInspector } from "@/components/chat/CitationInspector";
import type { MessageCitation } from "@/types/conversation";

const SAMPLE_CITATION: MessageCitation = {
  id: "cit-2",
  citation_number: 2,
  chunk_id: "lora_p0004_c0001_3333bbbb4444",
  doc_id: "lora",
  document_title: "LoRA: Low-Rank Adaptation of Large Language Models",
  page: 4,
  excerpt: "LoRA freezes pre-trained model weights and injects trainable rank matrices.",
  created_at: "2026-12-27T10:00:00Z",
};

describe("CitationInspector", () => {
  it("renders desktop side panel with full provenance and closes cleanly", () => {
    vi.stubGlobal(
      "matchMedia",
      vi.fn().mockImplementation((query: string) => ({
        matches: query.includes("1024px"),
        media: query,
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    );
    const onClose = vi.fn();

    render(<CitationInspector citation={SAMPLE_CITATION} onClose={onClose} />);

    const aside = screen.getByRole("complementary", {
      name: /citation inspector/i,
    });
    expect(aside).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Citation [2]" }),
    ).toBeInTheDocument();
    expect(aside).toHaveTextContent(
      "LoRA: Low-Rank Adaptation of Large Language Models",
    );
    expect(aside).toHaveTextContent("Page 4");
    expect(screen.getByText("lora")).toBeInTheDocument();
    expect(
      screen.getByText("lora_p0004_c0001_3333bbbb4444"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "LoRA freezes pre-trained model weights and injects trainable rank matrices.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/direct pdf page rendering is not enabled/i),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /close citation inspector/i }),
    );
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("renders accessible modal dialog on mobile viewports and closes on Escape", () => {
    vi.stubGlobal(
      "matchMedia",
      vi.fn().mockImplementation(() => ({
        matches: false,
        media: "(min-width: 1024px)",
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      })),
    );
    const onClose = vi.fn();

    render(
      <CitationInspector
        citation={{ ...SAMPLE_CITATION, excerpt: null }}
        onClose={onClose}
      />,
    );

    expect(
      screen.getByRole("dialog", { name: /citation inspector/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Excerpt unavailable for this citation."),
    ).toBeInTheDocument();

    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
