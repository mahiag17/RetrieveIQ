import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ChatPage } from "@/pages/ChatPage";
import { ApiClientError } from "@/services/apiClient";
import * as conversationService from "@/services/conversationService";
import * as documentService from "@/services/documentService";
import * as healthService from "@/services/healthService";
import type {
  ConversationSummary,
  ConversationTurnResponse,
  Message,
  MessageCitation,
} from "@/types/conversation";

function renderChatPage() {
  return render(
    <MemoryRouter initialEntries={["/chat"]}>
      <ChatPage />
    </MemoryRouter>,
  );
}

const CONVO_1: ConversationSummary = {
  id: "11111111-1111-4111-8111-111111111111",
  user_id: "user-1",
  title: "Attention Mechanism",
  message_count: 2,
  created_at: "2026-12-27T08:00:00Z",
  updated_at: "2026-12-27T08:05:00Z",
};

const CONVO_2: ConversationSummary = {
  id: "22222222-2222-4222-8222-222222222222",
  user_id: "user-1",
  title: "LoRA Fine-Tuning",
  message_count: 0,
  created_at: "2026-12-27T09:00:00Z",
  updated_at: "2026-12-27T09:00:00Z",
};

const SAMPLE_CIT: MessageCitation = {
  id: "cit-10",
  citation_number: 1,
  chunk_id: "attention_is_all_you_need_p0003_c0000_1111",
  doc_id: "attention_is_all_you_need",
  document_title: "Attention Is All You Need",
  page: 3,
  excerpt: "The Transformer relies entirely on self-attention mechanisms.",
  created_at: "2026-12-27T08:05:00Z",
};

const HISTORY_MESSAGES: Message[] = [
  {
    id: "msg-u1",
    conversation_id: CONVO_1.id,
    role: "user",
    content: "What replaces recurrence in the Transformer?",
    citations: [],
    created_at: "2026-12-27T08:04:00Z",
  },
  {
    id: "msg-a1",
    conversation_id: CONVO_1.id,
    role: "assistant",
    content: "The Transformer uses self-attention mechanisms instead of recurrence [1].",
    citations: [SAMPLE_CIT],
    created_at: "2026-12-27T08:05:00Z",
  },
];

describe("ChatPage", () => {
  beforeEach(() => {
    vi.spyOn(healthService, "checkHealth").mockResolvedValue({ status: "ok" });
    vi.spyOn(documentService, "listDocuments").mockResolvedValue({
      items: [],
      total: 0,
      limit: 100,
      offset: 0,
    });
  });

  it("renders conversation list, opens an existing conversation, and opens citation inspector", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_1, CONVO_2],
      total: 2,
      limit: 20,
      offset: 0,
    });
    const listMessagesSpy = vi
      .spyOn(conversationService, "listMessages")
      .mockResolvedValue({
        conversation_id: CONVO_1.id,
        items: HISTORY_MESSAGES,
        total: 2,
        limit: 50,
        offset: 0,
      });

    renderChatPage();

    expect(await screen.findByText("Attention Mechanism")).toBeInTheDocument();
    expect(screen.getByText("LoRA Fine-Tuning")).toBeInTheDocument();
    expect(
      screen.getByText("Start a cited research conversation"),
    ).toBeInTheDocument();

    // Open existing conversation
    await user.click(screen.getByRole("button", { name: /^attention mechanism/i }));

    await waitFor(() => {
      expect(listMessagesSpy).toHaveBeenCalledWith(
        CONVO_1.id,
        expect.objectContaining({ limit: 50, offset: 0 }),
      );
    });

    expect(
      await screen.findByText("What replaces recurrence in the Transformer?"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "The Transformer relies entirely on self-attention mechanisms.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByText("Page 3")).toBeInTheDocument();

    // Clicking the citation card opens CitationInspector
    await user.click(
      screen.getByRole("button", {
        name: /inspect citation \[1\] from Attention Is All You Need/i,
      }),
    );

    const inspector = screen.getByRole("complementary", {
      name: /citation inspector/i,
    });
    expect(inspector).toBeInTheDocument();
    expect(inspector).toHaveTextContent("Citation [1]");
    expect(inspector).toHaveTextContent(
      "attention_is_all_you_need_p0003_c0000_1111",
    );
  });

  it("creates a new conversation, submits user question, prevents duplicate submits, and handles abstention", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });
    const newConvo: ConversationSummary = {
      id: "33333333-3333-4333-8333-333333333333",
      user_id: "user-1",
      title: "New Conversation",
      message_count: 0,
      created_at: "2026-12-27T10:00:00Z",
      updated_at: "2026-12-27T10:00:00Z",
    };
    const createSpy = vi
      .spyOn(conversationService, "createConversation")
      .mockResolvedValue(newConvo);

    let resolveTurn!: (val: ConversationTurnResponse) => void;
    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveTurn = resolve;
          }),
      )
      .mockResolvedValueOnce({
        conversation_id: newConvo.id,
        user_message: {
          id: "msg-u3",
          conversation_id: newConvo.id,
          role: "user",
          content: "What was the weather on publication day?",
          citations: [],
          created_at: "2026-12-27T10:03:00Z",
        },
        assistant_message: {
          id: "msg-a3",
          conversation_id: newConvo.id,
          role: "assistant",
          content:
            "Insufficient verified evidence in the provided papers to answer this question.",
          citations: [],
          created_at: "2026-12-27T10:03:01Z",
        },
        citations: [],
        abstained: true,
        retrieval_attempts: 3,
        retry_count: 2,
        evidence_grade: "insufficient",
        verification_is_valid: true,
      });

    renderChatPage();
    await screen.findByText("No conversations yet");

    // Create new conversation
    await user.click(screen.getByRole("button", { name: /new chat/i }));
    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("Ask your first question")).toBeInTheDocument();

    // Type and double-submit quickly -> sendMessage called only once
    const input = screen.getByLabelText("Ask a research question");
    await user.type(input, "How does self-attention work?");
    const sendBtn = screen.getByRole("button", { name: /send/i });
    fireEvent.click(sendBtn);
    fireEvent.click(sendBtn);

    expect(sendSpy).toHaveBeenCalledTimes(1);

    resolveTurn({
      conversation_id: newConvo.id,
      user_message: {
        id: "msg-u2",
        conversation_id: newConvo.id,
        role: "user",
        content: "How does self-attention work?",
        citations: [],
        created_at: "2026-12-27T10:01:00Z",
      },
      assistant_message: {
        id: "msg-a2",
        conversation_id: newConvo.id,
        role: "assistant",
        content: "Self-attention relates sequence positions [1].",
        citations: [SAMPLE_CIT],
        created_at: "2026-12-27T10:01:02Z",
      },
      citations: [SAMPLE_CIT],
      abstained: false,
      retrieval_attempts: 1,
      retry_count: 0,
      evidence_grade: "sufficient",
      verification_is_valid: true,
    });

    expect(
      await screen.findByText(
        "The Transformer relies entirely on self-attention mechanisms.",
      ),
    ).toBeInTheDocument();

    // Expand technical agent metadata
    await user.click(
      screen.getByRole("button", { name: /evidence & agent details/i }),
    );
    expect(screen.getByText("sufficient")).toBeInTheDocument();

    // Second turn: abstention response renders cleanly without citations
    await user.type(input, "What was the weather on publication day?{Enter}");
    expect(
      await screen.findByText("Insufficient Evidence"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/the assistant abstained because/i),
    ).toBeInTheDocument();
  });

  it("synchronizes message history on HTTP 503 without duplicating user message", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_2],
      total: 1,
      limit: 20,
      offset: 0,
    });
    const listMessagesSpy = vi
      .spyOn(conversationService, "listMessages")
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [],
        total: 0,
        limit: 50,
        offset: 0,
      })
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [
          {
            id: "persisted-u-503",
            conversation_id: CONVO_2.id,
            role: "user",
            content: "What rank r does LoRA use?",
            citations: [],
            created_at: "2026-12-27T10:10:00Z",
          },
        ],
        total: 1,
        limit: 50,
        offset: 0,
      });

    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockRejectedValueOnce(
        new ApiClientError(
          "Language model service is temporarily busy or unavailable; please retry shortly.",
          { status: 503 },
        ),
      );

    renderChatPage();
    await user.click(await screen.findByRole("button", { name: /^lora fine-tuning/i }));

    const input = screen.getByLabelText("Ask a research question");
    await user.type(input, "What rank r does LoRA use?");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(
      await screen.findByText(/your question was saved, but the assistant reply/i),
    ).toBeInTheDocument();

    // Did NOT automatically retry sendMessage; refreshed message history once
    expect(sendSpy).toHaveBeenCalledTimes(1);
    expect(listMessagesSpy).toHaveBeenCalledTimes(2);

    // Persisted user message renders exactly once (no duplicate optimistic bubble)
    expect(screen.getAllByText("What rank r does LoRA use?")).toHaveLength(1);
  });

  it("confirms and deletes a conversation cleanly", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations")
      .mockResolvedValueOnce({
        items: [CONVO_1, CONVO_2],
        total: 2,
        limit: 20,
        offset: 0,
      })
      .mockResolvedValueOnce({
        items: [CONVO_2],
        total: 1,
        limit: 20,
        offset: 0,
      });
    vi.spyOn(conversationService, "listMessages").mockResolvedValue({
      conversation_id: CONVO_1.id,
      items: HISTORY_MESSAGES,
      total: 2,
      limit: 50,
      offset: 0,
    });
    const deleteSpy = vi
      .spyOn(conversationService, "deleteConversation")
      .mockResolvedValue({
        id: CONVO_1.id,
        deleted: true,
        messages_deleted: 2,
      });

    renderChatPage();
    await user.click(await screen.findByRole("button", { name: /^attention mechanism/i }));
    await screen.findByText("What replaces recurrence in the Transformer?");

    await user.click(
      screen.getByRole("button", {
        name: "Delete conversation Attention Mechanism",
      }),
    );
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText(/removes 2 messages/i)).toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: "Delete conversation" }),
    );

    await waitFor(() => {
      expect(deleteSpy).toHaveBeenCalledWith(CONVO_1.id);
    });
    await waitFor(() => {
      expect(screen.queryByText("Attention Mechanism")).not.toBeInTheDocument();
    });
    expect(
      screen.getByText("Start a cited research conversation"),
    ).toBeInTheDocument();
  });

  it("restores active conversation history when loaded with ?conversation query parameter", async () => {
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_1, CONVO_2],
      total: 2,
      limit: 20,
      offset: 0,
    });
    const listMessagesSpy = vi
      .spyOn(conversationService, "listMessages")
      .mockResolvedValue({
        conversation_id: CONVO_1.id,
        items: HISTORY_MESSAGES,
        total: 2,
        limit: 50,
        offset: 0,
      });

    render(
      <MemoryRouter initialEntries={[`/chat?conversation=${CONVO_1.id}`]}>
        <ChatPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(listMessagesSpy).toHaveBeenCalledWith(
        CONVO_1.id,
        expect.objectContaining({ limit: 50, offset: 0 }),
      );
    });

    expect(
      await screen.findByText("What replaces recurrence in the Transformer?"),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "The Transformer relies entirely on self-attention mechanisms.",
      ),
    ).toBeInTheDocument();
  });

  it("displays latest messages when total > 50 and preserves newly saved question after 503", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_1],
      total: 1,
      limit: 20,
      offset: 0,
    });

    const olderSummaryPage: Message[] = Array.from({ length: 50 }, (_, idx) => ({
      id: `old-${idx + 1}`,
      conversation_id: CONVO_1.id,
      role: idx % 2 === 0 ? "user" : "assistant",
      content: `Old message #${idx + 1}`,
      citations: [],
      created_at: "2026-12-27T08:00:00Z",
    }));

    const tailBeforeSend: Message[] = [
      ...Array.from({ length: 49 }, (_, idx) => ({
        id: `tail-${idx + 6}`,
        conversation_id: CONVO_1.id,
        role: (idx % 2 === 0 ? "user" : "assistant") as "user" | "assistant",
        content: `Tail message #${idx + 6}`,
        citations: [],
        created_at: "2026-12-27T08:30:00Z",
      })),
      {
        id: "msg-55",
        conversation_id: CONVO_1.id,
        role: "assistant",
        content: "Latest persisted reply #55",
        citations: [],
        created_at: "2026-12-27T08:55:00Z",
      },
    ];

    const tailAfter503: Message[] = [
      ...tailBeforeSend.slice(1),
      {
        id: "msg-56-saved",
        conversation_id: CONVO_1.id,
        role: "user",
        content: "Saved question #56 after 503",
        citations: [],
        created_at: "2026-12-27T09:00:00Z",
      },
    ];

    const listMessagesSpy = vi
      .spyOn(conversationService, "listMessages")
      // Initial tail-window probe (offset 0) -> total 55
      .mockResolvedValueOnce({
        conversation_id: CONVO_1.id,
        items: olderSummaryPage,
        total: 55,
        limit: 50,
        offset: 0,
      })
      // Tail fetch (offset 5)
      .mockResolvedValueOnce({
        conversation_id: CONVO_1.id,
        items: tailBeforeSend,
        total: 55,
        limit: 50,
        offset: 5,
      })
      // Post-503 sync probe (offset 0) -> total 56
      .mockResolvedValueOnce({
        conversation_id: CONVO_1.id,
        items: olderSummaryPage,
        total: 56,
        limit: 50,
        offset: 0,
      })
      // Post-503 tail fetch (offset 6)
      .mockResolvedValueOnce({
        conversation_id: CONVO_1.id,
        items: tailAfter503,
        total: 56,
        limit: 50,
        offset: 6,
      });

    vi.spyOn(conversationService, "sendMessage").mockRejectedValueOnce(
      new ApiClientError("Service busy", { status: 503 }),
    );

    render(
      <MemoryRouter initialEntries={[`/chat?conversation=${CONVO_1.id}`]}>
        <ChatPage />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText("Latest persisted reply #55"),
    ).toBeInTheDocument();
    expect(screen.queryByText("Old message #1")).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /load older messages/i }),
    ).toBeInTheDocument();

    const input = screen.getByLabelText("Ask a research question");
    await user.type(input, "Saved question #56 after 503");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(
      await screen.findByText(/your question was saved, but the assistant reply/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Saved question #56 after 503"),
    ).toBeInTheDocument();
    expect(listMessagesSpy).toHaveBeenCalledWith(
      CONVO_1.id,
      expect.objectContaining({ limit: 50, offset: 6 }),
    );
  });

  it("restores draft and does not claim saved when pre-commit 503 or history sync fails, and reuses client_message_id", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_2],
      total: 1,
      limit: 20,
      offset: 0,
    });
    vi.spyOn(conversationService, "listMessages")
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [],
        total: 0,
        limit: 50,
        offset: 0,
      })
      // Post-503 sync returns empty list -> question was NOT saved in DB!
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [],
        total: 0,
        limit: 50,
        offset: 0,
      })
      // Next error has history sync fail altogether
      .mockRejectedValueOnce(new Error("History sync network failure"));

    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockRejectedValueOnce(
        new ApiClientError("Database unavailable", { status: 503 }),
      )
      .mockRejectedValueOnce(
        new ApiClientError("Gateway timeout", { status: 502 }),
      )
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        user_message: {
          id: "msg-u-recovered",
          conversation_id: CONVO_2.id,
          role: "user",
          content: "Unsaved question to retry",
          citations: [],
          created_at: "2026-12-27T11:00:00Z",
        },
        assistant_message: {
          id: "msg-a-recovered",
          conversation_id: CONVO_2.id,
          role: "assistant",
          content: "Recovered reply [1].",
          citations: [SAMPLE_CIT],
          created_at: "2026-12-27T11:00:02Z",
        },
        citations: [SAMPLE_CIT],
        abstained: false,
        retrieval_attempts: 1,
        retry_count: 0,
        evidence_grade: "sufficient",
        verification_is_valid: true,
      });

    renderChatPage();
    await user.click(await screen.findByRole("button", { name: /^lora fine-tuning/i }));

    const input = screen.getByLabelText(
      "Ask a research question",
    ) as HTMLTextAreaElement;
    await user.type(input, "Unsaved question to retry");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(
      await screen.findByText(/your question was not saved/i),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/your question was saved/i),
    ).not.toBeInTheDocument();
    expect(input.value).toBe("Unsaved question to retry");
    expect(
      screen.queryByText("Unsaved question to retry", { selector: "p" }),
    ).not.toBeInTheDocument();

    const firstClientId = sendSpy.mock.calls[0][1].client_message_id;
    expect(firstClientId).toBeTruthy();

    // Retry while draft still has restored question -> triggers history sync failure path
    await user.click(screen.getByRole("button", { name: /send/i }));
    expect(
      await screen.findByText(/conversation history could not be synced/i),
    ).toBeInTheDocument();
    expect(input.value).toBe("Unsaved question to retry");
    expect(
      screen.queryByText("Unsaved question to retry", { selector: "p" }),
    ).not.toBeInTheDocument();
    expect(sendSpy.mock.calls[1][1].client_message_id).toBe(firstClientId);

    // Retry again -> succeeds cleanly with same client_message_id and single persisted user message
    await user.click(screen.getByRole("button", { name: /send/i }));
    expect(await screen.findByText(/Recovered reply/i)).toBeInTheDocument();
    expect(sendSpy.mock.calls[2][1].client_message_id).toBe(firstClientId);
    expect(screen.getAllByText("Unsaved question to retry")).toHaveLength(1);
  });

  it("retries assistant generation for an already-saved 503 question without duplicating user messages", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_2],
      total: 1,
      limit: 20,
      offset: 0,
    });
    vi.spyOn(conversationService, "listMessages")
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [],
        total: 0,
        limit: 50,
        offset: 0,
      })
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        items: [
          {
            id: "persisted-saved-u",
            conversation_id: CONVO_2.id,
            role: "user",
            content: "Saved question needing reply retry",
            citations: [],
            created_at: "2026-12-27T11:05:00Z",
          },
        ],
        total: 1,
        limit: 50,
        offset: 0,
      });

    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockRejectedValueOnce(new ApiClientError("Gemini busy", { status: 503 }))
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        user_message: {
          id: "persisted-saved-u",
          conversation_id: CONVO_2.id,
          role: "user",
          content: "Saved question needing reply retry",
          citations: [],
          created_at: "2026-12-27T11:05:00Z",
        },
        assistant_message: {
          id: "msg-a-after-retry",
          conversation_id: CONVO_2.id,
          role: "assistant",
          content: "Assistant reply after retry [1].",
          citations: [SAMPLE_CIT],
          created_at: "2026-12-27T11:05:05Z",
        },
        citations: [SAMPLE_CIT],
        abstained: false,
        retrieval_attempts: 1,
        retry_count: 0,
        evidence_grade: "sufficient",
        verification_is_valid: true,
      });

    renderChatPage();
    await user.click(await screen.findByRole("button", { name: /^lora fine-tuning/i }));

    const input = screen.getByLabelText("Ask a research question");
    await user.type(input, "Saved question needing reply retry");
    await user.click(screen.getByRole("button", { name: /send/i }));

    expect(
      await screen.findByText(/your question was saved, but the assistant reply/i),
    ).toBeInTheDocument();

    // Click Retry button on ErrorBanner -> reuses client_message_id and preserves single user bubble
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText(/Assistant reply after retry/i),
    ).toBeInTheDocument();
    expect(sendSpy).toHaveBeenCalledTimes(2);
    expect(sendSpy.mock.calls[1][1].client_message_id).toBe(
      sendSpy.mock.calls[0][1].client_message_id,
    );
    expect(
      screen.getAllByText("Saved question needing reply retry"),
    ).toHaveLength(1);
  });

  it("shows Retry after browser refresh for an unanswered legacy message without client_message_id and completes without duplication", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_2],
      total: 1,
      limit: 20,
      offset: 0,
    });
    const legacyUnanswered: Message = {
      id: "legacy-user-msg-1",
      conversation_id: CONVO_2.id,
      role: "user",
      content: "Legacy unanswered question before migration",
      client_message_id: null,
      citations: [],
      created_at: "2026-12-27T08:00:00Z",
    };
    vi.spyOn(conversationService, "listMessages").mockResolvedValue({
      conversation_id: CONVO_2.id,
      items: [legacyUnanswered],
      total: 1,
      limit: 50,
      offset: 0,
    });
    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        user_message: legacyUnanswered,
        assistant_message: {
          id: "msg-a-legacy-ok",
          conversation_id: CONVO_2.id,
          role: "assistant",
          content: "Legacy retry answer [1].",
          citations: [SAMPLE_CIT],
          created_at: "2026-12-30T12:00:00Z",
        },
        citations: [SAMPLE_CIT],
        abstained: false,
        retrieval_attempts: 1,
        retry_count: 0,
        evidence_grade: "sufficient",
        verification_is_valid: true,
      });

    render(
      <MemoryRouter initialEntries={[`/chat?conversation=${CONVO_2.id}`]}>
        <ChatPage />
      </MemoryRouter>,
    );

    expect(
      await screen.findByText(/does not have an assistant reply yet/i),
    ).toBeInTheDocument();
    const retryBtn = screen.getByRole("button", { name: "Retry" });

    await user.click(retryBtn);
    expect(
      await screen.findByText(/Legacy retry answer/i),
    ).toBeInTheDocument();
    expect(sendSpy).toHaveBeenCalledWith(
      CONVO_2.id,
      expect.objectContaining({
        role: "user",
        content: "Legacy unanswered question before migration",
        retry_message_id: "legacy-user-msg-1",
      }),
    );
    expect(sendSpy.mock.calls[0][1].client_message_id).toBeUndefined();
    expect(
      screen.getAllByText("Legacy unanswered question before migration"),
    ).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();
  });

  it("shows Retry when switching to an unanswered conversation and hides Retry on completed conversations", async () => {
    const user = userEvent.setup();
    vi.spyOn(conversationService, "listConversations").mockResolvedValue({
      items: [CONVO_1, CONVO_2],
      total: 2,
      limit: 20,
      offset: 0,
    });
    const unansweredWithClientId: Message = {
      id: "unans-user-2",
      conversation_id: CONVO_2.id,
      role: "user",
      content: "Switched thread unanswered question",
      client_message_id: "cmsg-switched-99",
      citations: [],
      created_at: "2026-12-30T11:00:00Z",
    };
    vi.spyOn(conversationService, "listMessages").mockImplementation(
      async (convoId) => {
        if (convoId === CONVO_1.id) {
          return {
            conversation_id: CONVO_1.id,
            items: HISTORY_MESSAGES,
            total: HISTORY_MESSAGES.length,
            limit: 50,
            offset: 0,
          };
        }
        return {
          conversation_id: CONVO_2.id,
          items: [unansweredWithClientId],
          total: 1,
          limit: 50,
          offset: 0,
        };
      },
    );
    const sendSpy = vi
      .spyOn(conversationService, "sendMessage")
      .mockResolvedValueOnce({
        conversation_id: CONVO_2.id,
        user_message: unansweredWithClientId,
        assistant_message: {
          id: "msg-a-switched-ok",
          conversation_id: CONVO_2.id,
          role: "assistant",
          content: "Switched conversation reply [1].",
          citations: [SAMPLE_CIT],
          created_at: "2026-12-30T12:01:00Z",
        },
        citations: [SAMPLE_CIT],
        abstained: false,
        retrieval_attempts: 1,
        retry_count: 0,
        evidence_grade: "sufficient",
        verification_is_valid: true,
      });

    renderChatPage();

    // Open completed CONVO_1 -> NO Retry button shown
    await user.click(
      await screen.findByRole("button", { name: /^attention mechanism/i }),
    );
    expect(
      await screen.findByText("What replaces recurrence in the Transformer?"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();

    // Switch to CONVO_2 ending with unanswered user message -> Retry appears
    await user.click(
      screen.getByRole("button", { name: /^lora fine-tuning/i }),
    );
    expect(
      await screen.findByText(/does not have an assistant reply yet/i),
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(
      await screen.findByText(/Switched conversation reply/i),
    ).toBeInTheDocument();
    expect(sendSpy).toHaveBeenCalledWith(
      CONVO_2.id,
      expect.objectContaining({
        client_message_id: "cmsg-switched-99",
        retry_message_id: "unans-user-2",
      }),
    );
    expect(
      screen.getAllByText("Switched thread unanswered question"),
    ).toHaveLength(1);
  });
});
