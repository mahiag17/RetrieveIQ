import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MessageBubble } from "@/components/chat/MessageBubble";
import type { Message } from "@/types/conversation";

function makeMessage(overrides: Partial<Message> = {}): Message {
  return {
    id: "msg-1",
    conversation_id: "conv-1",
    role: "user",
    content: "What is self-attention?",
    citations: [],
    created_at: "2026-12-30T10:05:00Z",
    ...overrides,
  };
}

describe("MessageBubble timestamps", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("formats same-day messages as short time and includes date for different calendar dates", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 11, 30, 18, 10, 0));

    const sameDayDate = new Date(2026, 11, 30, 18, 5, 0);
    const olderDayDate = new Date(2026, 11, 27, 18, 31, 0);
    const priorYearDate = new Date(2025, 11, 27, 18, 31, 0);

    const expectedSameDay = sameDayDate.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
    });
    const expectedOlderDay = olderDayDate.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
    const expectedPriorYear = priorYearDate.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });

    render(
      <div>
        <MessageBubble
          message={makeMessage({
            id: "m-same",
            created_at: sameDayDate.toISOString(),
          })}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
        <MessageBubble
          message={makeMessage({
            id: "m-older",
            created_at: olderDayDate.toISOString(),
          })}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
        <MessageBubble
          message={makeMessage({
            id: "m-year",
            created_at: priorYearDate.toISOString(),
          })}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
      </div>,
    );

    expect(expectedSameDay).not.toMatch(/Dec/);
    expect(expectedOlderDay).toMatch(/Dec\s+27|27\s+Dec/);
    expect(expectedPriorYear).toMatch(/2025/);
    expect(screen.getByText(expectedSameDay)).toBeInTheDocument();
    expect(screen.getByText(expectedOlderDay)).toBeInTheDocument();
    expect(screen.getByText(expectedPriorYear)).toBeInTheDocument();
  });

  it("distinguishes cross-day messages visually inside MessageBubble without reordering", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date(2026, 11, 30, 18, 10, 0));

    const olderUserDate = new Date(2026, 11, 27, 18, 31, 0);
    const todayAssistantDate = new Date(2026, 11, 30, 18, 5, 0);

    const olderUserMsg = makeMessage({
      id: "u-old",
      role: "user",
      content: "Older question",
      created_at: olderUserDate.toISOString(),
    });
    const todayAssistantMsg = makeMessage({
      id: "a-today",
      role: "assistant",
      content: "Today reply",
      created_at: todayAssistantDate.toISOString(),
    });

    const { container } = render(
      <div>
        <MessageBubble
          message={olderUserMsg}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
        <MessageBubble
          message={todayAssistantMsg}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
      </div>,
    );

    const expectedOlder = olderUserDate.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
    const expectedToday = todayAssistantDate.toLocaleTimeString(undefined, {
      hour: "2-digit",
      minute: "2-digit",
    });
    expect(expectedOlder).not.toEqual(expectedToday);
    expect(screen.getByText(expectedOlder)).toBeInTheDocument();
    expect(screen.getByText(expectedToday)).toBeInTheDocument();
    expect(container.textContent?.indexOf("Older question")).toBeLessThan(
      container.textContent?.indexOf("Today reply") ?? -1,
    );
  });

  it("handles invalid or missing timestamps safely without crashing", () => {
    render(
      <div>
        <MessageBubble
          message={makeMessage({ id: "m-invalid", created_at: "not-a-timestamp" })}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
        <MessageBubble
          message={makeMessage({ id: "m-empty", created_at: "" })}
          selectedCitationId={null}
          onSelectCitation={vi.fn()}
        />
      </div>,
    );
    expect(screen.getAllByText("What is self-attention?")).toHaveLength(2);
  });
});
