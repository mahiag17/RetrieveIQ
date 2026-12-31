import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { useSearchParams } from "react-router-dom";
import {
  Loader2,
  SendHorizontal,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { CitationInspector } from "@/components/chat/CitationInspector";
import { ConversationSidebar } from "@/components/chat/ConversationSidebar";
import { MessageBubble } from "@/components/chat/MessageBubble";
import { AppLayout } from "@/components/layout/AppLayout";
import { useOptionalAuth } from "@/hooks/useAuth";
import {
  Button,
  Card,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from "@/components/ui";
import { ApiClientError } from "@/services/apiClient";
import {
  createConversation,
  deleteConversation,
  listConversations,
  listMessages,
  sendMessage,
} from "@/services/conversationService";
import { listDocuments } from "@/services/documentService";
import type {
  ConversationSummary,
  Message,
  MessageCitation,
  TurnDiagnostics,
} from "@/types/conversation";
import type { DocumentSummary } from "@/types/document";

const CONVERSATION_PAGE_SIZE = 20;
const MESSAGE_PAGE_SIZE = 50;

function createClientMessageId(): string {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return crypto.randomUUID();
  }
  return `cmsg-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

async function fetchLatestMessagesWindow(
  conversationId: string,
  signal?: AbortSignal,
): Promise<{ items: Message[]; total: number; windowStartOffset: number }> {
  const firstPage = await listMessages(conversationId, {
    limit: MESSAGE_PAGE_SIZE,
    offset: 0,
    signal,
  });
  if (firstPage.total <= MESSAGE_PAGE_SIZE) {
    return {
      items: firstPage.items,
      total: firstPage.total,
      windowStartOffset: 0,
    };
  }
  const tailOffset = Math.max(0, firstPage.total - MESSAGE_PAGE_SIZE);
  const tailPage = await listMessages(conversationId, {
    limit: MESSAGE_PAGE_SIZE,
    offset: tailOffset,
    signal,
  });
  return {
    items: tailPage.items,
    total: tailPage.total,
    windowStartOffset: tailOffset,
  };
}

function detectPendingUnansweredMessage(
  items: Message[],
  conversationId: string,
): {
  content: string;
  clientMessageId: string | null;
  retryMessageId: string;
  conversationId: string;
} | null {
  if (items.length === 0) {
    return null;
  }
  const lastMsg = items[items.length - 1];
  if (lastMsg.role !== "user" || lastMsg.id.startsWith("optimistic-")) {
    return null;
  }
  return {
    content: lastMsg.content,
    clientMessageId: lastMsg.client_message_id ?? null,
    retryMessageId: lastMsg.id,
    conversationId,
  };
}

function mergeUniqueMessages(
  existing: Message[],
  incoming: Message[],
): Message[] {
  const map = new Map<string, Message>();
  for (const msg of existing) {
    if (!msg.id.startsWith("optimistic-")) {
      map.set(msg.id, msg);
    }
  }
  for (const msg of incoming) {
    map.set(msg.id, msg);
  }
  return Array.from(map.values());
}

export function ChatPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialConvoId = searchParams.get("conversation");
  const initialConvoIdRef = useRef<string | null>(initialConvoId);

  // Conversations list state
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [totalConversations, setTotalConversations] = useState(0);
  const [isLoadingConvos, setIsLoadingConvos] = useState(true);
  const [isLoadingMoreConvos, setIsLoadingMoreConvos] = useState(false);
  const [convosError, setConvosError] = useState<string | null>(null);
  const [isCreatingConvo, setIsCreatingConvo] = useState(false);

  // Active thread state
  const [activeConversationId, setActiveConversationId] = useState<
    string | null
  >(() => initialConvoId);
  const [messages, setMessages] = useState<Message[]>([]);
  const [windowStartOffset, setWindowStartOffset] = useState(0);
  const [isLoadingMessages, setIsLoadingMessages] = useState(() =>
    Boolean(initialConvoId),
  );
  const [isLoadingMoreMessages, setIsLoadingMoreMessages] = useState(false);
  const [messagesError, setMessagesError] = useState<string | null>(null);
  const [turnDiagnosticsByMsgId, setTurnDiagnosticsByMsgId] = useState<
    Record<string, TurnDiagnostics>
  >({});

  // Sending & composer state
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [sendError, setSendError] = useState<string | null>(null);
  const [savedPendingReply, setSavedPendingReply] = useState<{
    content: string;
    clientMessageId?: string | null;
    retryMessageId?: string | null;
    conversationId: string;
  } | null>(null);
  const sendingRef = useRef(false);
  const pendingDraftRetryRef = useRef<{
    content: string;
    clientMessageId: string;
    conversationId: string | null;
  } | null>(null);

  // Optional advanced retrieval controls
  const [showOptions, setShowOptions] = useState(false);
  const [availableDocs, setAvailableDocs] = useState<DocumentSummary[]>([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [topKInput, setTopKInput] = useState("");
  const [candidateKInput, setCandidateKInput] = useState("");
  const [maxRetriesInput, setMaxRetriesInput] = useState("");

  // Citation inspector state
  const [selectedCitation, setSelectedCitation] =
    useState<MessageCitation | null>(null);

  // Conversation deletion state
  const [deleteTarget, setDeleteTarget] =
    useState<ConversationSummary | null>(null);
  const [isDeletingConvo, setIsDeletingConvo] = useState(false);
  const [convoActionError, setConvoActionError] = useState<string | null>(null);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const messageFetchControllerRef = useRef<AbortController | null>(null);
  const auth = useOptionalAuth();
  const currentEpoch = auth?.sessionEpoch ?? 0;
  const activeEpochRef = useRef<number>(currentEpoch);
  const isMountedRef = useRef(true);

  useEffect(() => {
    activeEpochRef.current = currentEpoch;
  }, [currentEpoch]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  const fetchConversationsList = useCallback(async (signal?: AbortSignal) => {
    setIsLoadingConvos(true);
    setConvosError(null);
    try {
      const res = await listConversations({
        limit: CONVERSATION_PAGE_SIZE,
        offset: 0,
        signal,
      });
      if (signal?.aborted) {
        return;
      }
      setConversations(res.items);
      setTotalConversations(res.total);
    } catch (err) {
      if (
        signal?.aborted ||
        (err instanceof ApiClientError &&
          err.message === "Request was cancelled.")
      ) {
        return;
      }
      setConvosError(
        err instanceof Error ? err.message : "Failed to load conversations.",
      );
    } finally {
      if (!signal?.aborted) {
        setIsLoadingConvos(false);
      }
    }
  }, []);

  // Load initial conversations and completed document options on mount
  useEffect(() => {
    const controller = new AbortController();

    void listConversations({
      limit: CONVERSATION_PAGE_SIZE,
      offset: 0,
      signal: controller.signal,
    })
      .then((res) => {
        if (controller.signal.aborted) {
          return;
        }
        setConversations(res.items);
        setTotalConversations(res.total);
        setConvosError(null);
      })
      .catch((err) => {
        if (
          controller.signal.aborted ||
          (err instanceof ApiClientError &&
            err.message === "Request was cancelled.")
        ) {
          return;
        }
        setConvosError(
          err instanceof Error ? err.message : "Failed to load conversations.",
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsLoadingConvos(false);
        }
      });

    void listDocuments({
      limit: 100,
      offset: 0,
      status: "completed",
      signal: controller.signal,
    })
      .then((res) => {
        if (!controller.signal.aborted && res?.items) {
          setAvailableDocs(res.items);
        }
      })
      .catch(() => {
        // Optional document filter degrades gracefully to "All documents".
      });

    const initialConvoId = initialConvoIdRef.current;
    if (initialConvoId) {
      void fetchLatestMessagesWindow(initialConvoId, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) {
            setMessages(res.items);
            setWindowStartOffset(res.windowStartOffset);
            setMessagesError(null);
            const pending = detectPendingUnansweredMessage(
              res.items,
              initialConvoId,
            );
            setSavedPendingReply(pending);
            setSendError(
              pending
                ? "The last saved question does not have an assistant reply yet. Click Retry to generate a response."
                : null,
            );
          }
        })
        .catch((err) => {
          if (
            controller.signal.aborted ||
            (err instanceof ApiClientError &&
              err.message === "Request was cancelled.")
          ) {
            return;
          }
          setMessagesError(
            err instanceof Error
              ? err.message
              : "Failed to load message history.",
          );
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setIsLoadingMessages(false);
          }
        });
    }

    return () => {
      controller.abort();
      messageFetchControllerRef.current?.abort();
    };
  }, []);

  const loadConversationHistory = useCallback(async (conversationId: string) => {
    messageFetchControllerRef.current?.abort();
    const controller = new AbortController();
    messageFetchControllerRef.current = controller;

    setIsLoadingMessages(true);
    setMessagesError(null);

    try {
      const res = await fetchLatestMessagesWindow(
        conversationId,
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      setMessages(res.items);
      setWindowStartOffset(res.windowStartOffset);
      const pending = detectPendingUnansweredMessage(res.items, conversationId);
      setSavedPendingReply(pending);
      setSendError(
        pending
          ? "The last saved question does not have an assistant reply yet. Click Retry to generate a response."
          : null,
      );
    } catch (err) {
      if (
        controller.signal.aborted ||
        (err instanceof ApiClientError &&
          err.message === "Request was cancelled.")
      ) {
        return;
      }
      setMessagesError(
        err instanceof Error ? err.message : "Failed to load message history.",
      );
    } finally {
      if (messageFetchControllerRef.current === controller) {
        messageFetchControllerRef.current = null;
      }
      if (!controller.signal.aborted) {
        setIsLoadingMessages(false);
      }
    }
  }, []);

  const updateConversationQueryParam = useCallback(
    (conversationId: string | null) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (conversationId) {
            next.set("conversation", conversationId);
          } else {
            next.delete("conversation");
          }
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const handleSelectConversation = useCallback(
    (conversationId: string) => {
      if (conversationId === activeConversationId && !messagesError) {
        return;
      }
      setActiveConversationId(conversationId);
      updateConversationQueryParam(conversationId);
      setSelectedCitation(null);
      setSendError(null);
      setSavedPendingReply(null);
      pendingDraftRetryRef.current = null;
      setMessages([]);
      setWindowStartOffset(0);
      void loadConversationHistory(conversationId);
    },
    [
      activeConversationId,
      loadConversationHistory,
      messagesError,
      updateConversationQueryParam,
    ],
  );

  const handleCreateConversation = async () => {
    if (isCreatingConvo || isSending) {
      return;
    }
    setIsCreatingConvo(true);
    setConvoActionError(null);
    setSendError(null);
    setMessagesError(null);

    try {
      const created = await createConversation();
      setConversations((prev) => [
        created,
        ...prev.filter((c) => c.id !== created.id),
      ]);
      setTotalConversations((prev) => prev + 1);
      setActiveConversationId(created.id);
      updateConversationQueryParam(created.id);
      setMessages([]);
      setWindowStartOffset(0);
      setSelectedCitation(null);
      setSavedPendingReply(null);
      pendingDraftRetryRef.current = null;
    } catch (err) {
      setConvoActionError(
        err instanceof Error
          ? err.message
          : "Failed to create a new conversation.",
      );
    } finally {
      setIsCreatingConvo(false);
    }
  };

  const handleLoadMoreConversations = async () => {
    if (isLoadingMoreConvos) {
      return;
    }
    setIsLoadingMoreConvos(true);
    try {
      const res = await listConversations({
        limit: CONVERSATION_PAGE_SIZE,
        offset: conversations.length,
      });
      setConversations((prev) => {
        const seen = new Set(prev.map((c) => c.id));
        return [...prev, ...res.items.filter((c) => !seen.has(c.id))];
      });
      setTotalConversations(res.total);
    } catch (err) {
      setConvoActionError(
        err instanceof Error
          ? err.message
          : "Failed to load more conversations.",
      );
    } finally {
      setIsLoadingMoreConvos(false);
    }
  };

  const handleLoadOlderMessages = async () => {
    if (!activeConversationId || isLoadingMoreMessages || windowStartOffset <= 0) {
      return;
    }
    const nextOffset = Math.max(0, windowStartOffset - MESSAGE_PAGE_SIZE);
    const nextLimit = windowStartOffset - nextOffset;
    setIsLoadingMoreMessages(true);
    try {
      const res = await listMessages(activeConversationId, {
        limit: nextLimit,
        offset: nextOffset,
      });
      setMessages((prev) => mergeUniqueMessages(res.items, prev));
      setWindowStartOffset(nextOffset);
    } catch (err) {
      setMessagesError(
        err instanceof Error ? err.message : "Failed to load older messages.",
      );
    } finally {
      setIsLoadingMoreMessages(false);
    }
  };

  const handleConfirmDeleteConversation = async () => {
    if (!deleteTarget || isDeletingConvo) {
      return;
    }
    const target = deleteTarget;
    setIsDeletingConvo(true);
    setConvoActionError(null);

    try {
      await deleteConversation(target.id);
      setDeleteTarget(null);
      setConversations((prev) => prev.filter((c) => c.id !== target.id));
      setTotalConversations((prev) => Math.max(0, prev - 1));

      if (activeConversationId === target.id) {
        messageFetchControllerRef.current?.abort();
        setActiveConversationId(null);
        updateConversationQueryParam(null);
        setMessages([]);
        setWindowStartOffset(0);
        setSelectedCitation(null);
        setSendError(null);
        setSavedPendingReply(null);
        pendingDraftRetryRef.current = null;
        setMessagesError(null);
      }

      void fetchConversationsList();
    } catch (err) {
      setDeleteTarget(null);
      setConvoActionError(
        err instanceof Error ? err.message : "Failed to delete conversation.",
      );
    } finally {
      setIsDeletingConvo(false);
    }
  };

  const parseOptionalInt = (
    raw: string,
    label: string,
    min: number,
    max: number,
  ): { value?: number; error?: string } => {
    const trimmed = raw.trim();
    if (!trimmed) {
      return {};
    }
    const num = Number(trimmed);
    if (!Number.isInteger(num) || num < min || num > max) {
      return {
        error: `${label} must be a whole number between ${min} and ${max}.`,
      };
    }
    return { value: num };
  };

  const executeTurnSubmission = async (params: {
    trimmedContent: string;
    clientMessageId?: string | null;
    retryMessageId?: string | null;
    existingSavedRetry?: boolean;
    conversationOverrideId?: string;
    topK?: number;
    candidateK?: number;
    maxRetries?: number;
  }) => {
    const {
      trimmedContent,
      clientMessageId,
      retryMessageId,
      existingSavedRetry = false,
      conversationOverrideId,
      topK,
      candidateK,
      maxRetries,
    } = params;

    const requestEpoch = activeEpochRef.current;
    sendingRef.current = true;
    setIsSending(true);
    setSendError(null);
    setConvoActionError(null);

    let targetConversationId = conversationOverrideId ?? activeConversationId;
    const preSendIds = new Set(
      messages.filter((m) => !m.id.startsWith("optimistic-")).map((m) => m.id),
    );
    const optimisticId = existingSavedRetry
      ? null
      : `optimistic-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

    try {
      if (!targetConversationId) {
        const titleSnippet =
          trimmedContent.length > 72
            ? `${trimmedContent.slice(0, 69)}…`
            : trimmedContent;
        const created = await createConversation({ title: titleSnippet });
        if (!isMountedRef.current || requestEpoch !== activeEpochRef.current) {
          return;
        }
        targetConversationId = created.id;
        setActiveConversationId(created.id);
        updateConversationQueryParam(created.id);
        setConversations((prev) => [
          created,
          ...prev.filter((c) => c.id !== created.id),
        ]);
        setTotalConversations((prev) => prev + 1);
      }

      if (optimisticId) {
        const optimisticUserMsg: Message = {
          id: optimisticId,
          conversation_id: targetConversationId,
          role: "user",
          content: trimmedContent,
          client_message_id: clientMessageId,
          citations: [],
          created_at: new Date().toISOString(),
        };
        setMessages((prev) => [...prev, optimisticUserMsg]);
        setDraft("");
      }

      const turn = await sendMessage(targetConversationId, {
        role: "user",
        content: trimmedContent,
        top_k: topK,
        candidate_k: candidateK,
        doc_id: selectedDocId || undefined,
        max_retries: maxRetries,
        client_message_id: clientMessageId ?? undefined,
        retry_message_id: retryMessageId ?? undefined,
      });
      if (!isMountedRef.current || requestEpoch !== activeEpochRef.current) {
        return;
      }

      pendingDraftRetryRef.current = null;
      setSavedPendingReply(null);
      setMessages((prev) =>
        mergeUniqueMessages(prev, [turn.user_message, turn.assistant_message]),
      );
      setTurnDiagnosticsByMsgId((prev) => ({
        ...prev,
        [turn.assistant_message.id]: {
          abstained: turn.abstained,
          retrieval_attempts: turn.retrieval_attempts,
          retry_count: turn.retry_count,
          evidence_grade: turn.evidence_grade,
          verification_is_valid: turn.verification_is_valid,
        },
      }));

      // Synchronize conversation sidebar metadata silently without throwing if unavailable.
      void listConversations({ limit: CONVERSATION_PAGE_SIZE, offset: 0 })
        .then((res) => {
          if (
            isMountedRef.current &&
            requestEpoch === activeEpochRef.current &&
            res?.items
          ) {
            setConversations(res.items);
            setTotalConversations(res.total);
          }
        })
        .catch(() => {
          // Non-fatal sidebar metadata refresh failure.
        });
    } catch (err) {
      const apiErr = err instanceof ApiClientError ? err : null;
      if (
        !isMountedRef.current ||
        requestEpoch !== activeEpochRef.current ||
        apiErr?.isStaleSession
      ) {
        return;
      }
      const errMsg =
        err instanceof Error ? err.message : "Failed to send message.";
      const mightHaveSaved =
        targetConversationId !== null &&
        (apiErr === null ||
          apiErr.status === 502 ||
          apiErr.status === 503 ||
          apiErr.isNetworkError ||
          apiErr.isTimeout);

      if (!mightHaveSaved || !targetConversationId) {
        if (optimisticId) {
          setMessages((prev) => prev.filter((m) => m.id !== optimisticId));
        }
        if (existingSavedRetry) {
          setSendError(
            `Could not generate the assistant reply (${errMsg}). Click Retry to try again.`,
          );
          return;
        }
        pendingDraftRetryRef.current =
          apiErr && apiErr.status >= 400 && apiErr.status < 500
            ? null
            : clientMessageId
              ? {
                  content: trimmedContent,
                  clientMessageId,
                  conversationId: targetConversationId,
                }
              : null;
        setDraft((prev) => (prev.trim() ? prev : trimmedContent));
        setSendError(
          `Your question was not saved (${errMsg}). Your question has been restored to the input box.`,
        );
        return;
      }

      try {
        const synced = await fetchLatestMessagesWindow(targetConversationId);
        setMessages((prev) =>
          mergeUniqueMessages(
            prev.filter((m) => !m.id.startsWith("optimistic-")),
            synced.items,
          ),
        );
        setWindowStartOffset((prevStart) =>
          synced.windowStartOffset < prevStart
            ? synced.windowStartOffset
            : prevStart,
        );

        const persistedIndex = (() => {
          for (let i = synced.items.length - 1; i >= 0; i -= 1) {
            const candidate = synced.items[i];
            if (candidate.role !== "user") {
              continue;
            }
            if (retryMessageId && candidate.id === retryMessageId) {
              return i;
            }
            if (
              clientMessageId &&
              candidate.client_message_id &&
              candidate.client_message_id === clientMessageId
            ) {
              return i;
            }
            if (
              !preSendIds.has(candidate.id) &&
              candidate.content.trim() === trimmedContent
            ) {
              return i;
            }
          }
          return -1;
        })();

        const persistedUserMsg =
          persistedIndex >= 0 ? synced.items[persistedIndex] : null;
        const trailingAssistant =
          persistedIndex >= 0
            ? synced.items
                .slice(persistedIndex + 1)
                .find((m) => m.role === "assistant")
            : undefined;

        if (persistedUserMsg && trailingAssistant) {
          pendingDraftRetryRef.current = null;
          setSavedPendingReply(null);
          setSendError(null);
        } else if (persistedUserMsg || existingSavedRetry) {
          pendingDraftRetryRef.current = null;
          setSavedPendingReply({
            content: persistedUserMsg?.content ?? trimmedContent,
            clientMessageId:
              persistedUserMsg?.client_message_id ?? clientMessageId ?? null,
            retryMessageId: persistedUserMsg?.id ?? retryMessageId ?? null,
            conversationId: targetConversationId,
          });
          setSendError(
            `Your question was saved, but the assistant reply could not be generated (${errMsg}). You can retry generating the reply without duplicating your question.`,
          );
        } else {
          pendingDraftRetryRef.current = clientMessageId
            ? {
                content: trimmedContent,
                clientMessageId,
                conversationId: targetConversationId,
              }
            : null;
          setSavedPendingReply(null);
          setDraft((prev) => (prev.trim() ? prev : trimmedContent));
          setSendError(
            `Your question was not saved (${errMsg}). Your question has been restored to the input box so you can try again.`,
          );
        }
      } catch {
        // History synchronization failed: remove unverified optimistic bubble and preserve draft.
        if (optimisticId) {
          setMessages((prev) => prev.filter((m) => m.id !== optimisticId));
        }
        if (!existingSavedRetry) {
          pendingDraftRetryRef.current = clientMessageId
            ? {
                content: trimmedContent,
                clientMessageId,
                conversationId: targetConversationId,
              }
            : null;
          setDraft((prev) => (prev.trim() ? prev : trimmedContent));
        }
        setSendError(
          existingSavedRetry
            ? `Failed to generate the assistant reply (${errMsg}) and history could not be synced. Click Retry to try again.`
            : `Request failed (${errMsg}) and conversation history could not be synced. Your question has been restored to the input box.`,
        );
      }
    } finally {
      sendingRef.current = false;
      setIsSending(false);
    }
  };

  const handleSendMessage = async () => {
    if (sendingRef.current || isSending || isCreatingConvo) {
      return;
    }
    const trimmed = draft.trim();
    if (!trimmed) {
      setSendError("Please enter a research question.");
      return;
    }

    const topKCheck = parseOptionalInt(topKInput, "top_k", 1, 20);
    if (topKCheck.error) {
      setSendError(topKCheck.error);
      return;
    }
    const candKCheck = parseOptionalInt(candidateKInput, "candidate_k", 1, 50);
    if (candKCheck.error) {
      setSendError(candKCheck.error);
      return;
    }
    const retriesCheck = parseOptionalInt(maxRetriesInput, "max_retries", 0, 2);
    if (retriesCheck.error) {
      setSendError(retriesCheck.error);
      return;
    }

    const pendingRetry = pendingDraftRetryRef.current;
    const reuseId =
      pendingRetry &&
      pendingRetry.content === trimmed &&
      pendingRetry.conversationId === activeConversationId
        ? pendingRetry.clientMessageId
        : createClientMessageId();

    await executeTurnSubmission({
      trimmedContent: trimmed,
      clientMessageId: reuseId,
      topK: topKCheck.value,
      candidateK: candKCheck.value,
      maxRetries: retriesCheck.value,
    });
  };

  const handleRetrySavedReply = async () => {
    if (
      sendingRef.current ||
      isSending ||
      isCreatingConvo ||
      !savedPendingReply
    ) {
      return;
    }
    const topKCheck = parseOptionalInt(topKInput, "top_k", 1, 20);
    const candKCheck = parseOptionalInt(candidateKInput, "candidate_k", 1, 50);
    const retriesCheck = parseOptionalInt(maxRetriesInput, "max_retries", 0, 2);
    if (topKCheck.error || candKCheck.error || retriesCheck.error) {
      setSendError(
        topKCheck.error ?? candKCheck.error ?? retriesCheck.error ?? null,
      );
      return;
    }
    await executeTurnSubmission({
      trimmedContent: savedPendingReply.content,
      clientMessageId: savedPendingReply.clientMessageId,
      retryMessageId: savedPendingReply.retryMessageId,
      existingSavedRetry: true,
      conversationOverrideId: savedPendingReply.conversationId,
      topK: topKCheck.value,
      candidateK: candKCheck.value,
      maxRetries: retriesCheck.value,
    });
  };

  const handleFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    void handleSendMessage();
  };

  const handleTextareaKeyDown = (
    event: KeyboardEvent<HTMLTextAreaElement>,
  ) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      void handleSendMessage();
    }
  };

  useEffect(() => {
    if (typeof messagesEndRef.current?.scrollIntoView === "function") {
      messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages.length, isSending]);

  const activeConversation =
    conversations.find((c) => c.id === activeConversationId) ?? null;

  return (
    <AppLayout
      title="Research Assistant"
      subtitle="Ask questions across indexed papers with verifiable page-level citations."
    >
      <div className="flex flex-col gap-5 lg:flex-row lg:items-start">
        <div className="w-full shrink-0 lg:w-72">
          <div className="space-y-3">
            {convoActionError && (
              <ErrorBanner
                title="Conversation action failed"
                message={convoActionError}
                onDismiss={() => setConvoActionError(null)}
              />
            )}
            <ConversationSidebar
              conversations={conversations}
              total={totalConversations}
              activeConversationId={activeConversationId}
              loading={isLoadingConvos}
              creating={isCreatingConvo}
              error={convosError}
              onSelectConversation={handleSelectConversation}
              onCreateConversation={() => void handleCreateConversation()}
              onRequestDeleteConversation={(convo) => setDeleteTarget(convo)}
              onRetryLoad={() => void fetchConversationsList()}
              onLoadMore={() => void handleLoadMoreConversations()}
              loadingMore={isLoadingMoreConvos}
            />
          </div>
        </div>

        <section className="min-w-0 flex-1">
          <Card
            title={activeConversation?.title ?? "Research Assistant"}
            description="LangGraph evidence-graded retrieval with strict citation provenance."
            noPadding
            action={
              <button
                type="button"
                onClick={() => setShowOptions((prev) => !prev)}
                aria-expanded={showOptions}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-50 hover:text-slate-900"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Options</span>
              </button>
            }
          >
            {showOptions && (
              <div className="grid grid-cols-1 gap-3 border-b border-slate-200 bg-slate-50/80 px-4 py-3 text-xs sm:grid-cols-2 xl:grid-cols-4">
                <div>
                  <label
                    htmlFor="chat-doc-filter"
                    className="block font-medium text-slate-700"
                  >
                    Document Scope
                  </label>
                  <select
                    id="chat-doc-filter"
                    value={selectedDocId}
                    onChange={(e) => setSelectedDocId(e.target.value)}
                    className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-2 text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  >
                    <option value="">All indexed papers</option>
                    {availableDocs.map((doc) => (
                      <option key={doc.doc_id} value={doc.doc_id}>
                        {doc.title} ({doc.doc_id})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label
                    htmlFor="chat-top-k"
                    className="block font-medium text-slate-700"
                  >
                    top_k (1–20)
                  </label>
                  <input
                    id="chat-top-k"
                    type="number"
                    min={1}
                    max={20}
                    value={topKInput}
                    onChange={(e) => setTopKInput(e.target.value)}
                    placeholder="Default (5)"
                    className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label
                    htmlFor="chat-candidate-k"
                    className="block font-medium text-slate-700"
                  >
                    candidate_k (1–50)
                  </label>
                  <input
                    id="chat-candidate-k"
                    type="number"
                    min={1}
                    max={50}
                    value={candidateKInput}
                    onChange={(e) => setCandidateKInput(e.target.value)}
                    placeholder="Default (20)"
                    className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label
                    htmlFor="chat-max-retries"
                    className="block font-medium text-slate-700"
                  >
                    max_retries (0–2)
                  </label>
                  <input
                    id="chat-max-retries"
                    type="number"
                    min={0}
                    max={2}
                    value={maxRetriesInput}
                    onChange={(e) => setMaxRetriesInput(e.target.value)}
                    placeholder="Default (2)"
                    className="mt-1 h-8 w-full rounded-md border border-slate-300 bg-white px-2 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              </div>
            )}

            <div className="flex min-h-[28rem] flex-col justify-between lg:h-[calc(100vh-14.5rem)]">
              <div className="flex-1 space-y-4 overflow-y-auto p-4 sm:p-5">
                {messagesError && (
                  <ErrorBanner
                    title="Failed to load conversation"
                    message={messagesError}
                    onRetry={
                      activeConversationId
                        ? () =>
                            void loadConversationHistory(activeConversationId)
                        : undefined
                    }
                  />
                )}

                {isLoadingMessages ? (
                  <LoadingState
                    mode="skeleton"
                    rows={4}
                    label="Loading messages…"
                  />
                ) : messages.length === 0 && !messagesError ? (
                  <div className="flex h-full min-h-[16rem] items-center justify-center">
                    <EmptyState
                      icon={
                        <Sparkles
                          className="h-5 w-5 text-indigo-600"
                          aria-hidden="true"
                        />
                      }
                      title={
                        activeConversation
                          ? "Ask your first question"
                          : "Start a cited research conversation"
                      }
                      description="Ask any question about your indexed research papers. RetrieveIQ grades retrieved passages, preserves page provenance, and lets you inspect exact supporting excerpts."
                    />
                  </div>
                ) : (
                  <>
                    {windowStartOffset > 0 && (
                      <div className="pb-2 text-center">
                        <Button
                          variant="outline"
                          size="sm"
                          loading={isLoadingMoreMessages}
                          onClick={() => void handleLoadOlderMessages()}
                        >
                          Load older messages
                        </Button>
                      </div>
                    )}

                    {messages.map((msg) => (
                      <MessageBubble
                        key={msg.id}
                        message={msg}
                        turnDiagnostics={turnDiagnosticsByMsgId[msg.id]}
                        selectedCitationId={selectedCitation?.id ?? null}
                        onSelectCitation={setSelectedCitation}
                      />
                    ))}
                  </>
                )}

                {isSending && (
                  <div
                    role="status"
                    className="flex items-center gap-2 rounded-lg border border-indigo-100 bg-indigo-50/70 px-4 py-3 text-xs text-indigo-900"
                  >
                    <Loader2
                      className="h-4 w-4 animate-spin text-indigo-600"
                      aria-hidden="true"
                    />
                    <span>
                      Retrieving passages, grading evidence, and verifying
                      citations…
                    </span>
                  </div>
                )}

                <div ref={messagesEndRef} />
              </div>

              <div className="border-t border-slate-200 bg-slate-50/80 p-4">
                {sendError && (
                  <div className="mb-3">
                    <ErrorBanner
                      title="Message error"
                      message={sendError}
                      onRetry={
                        savedPendingReply
                          ? () => void handleRetrySavedReply()
                          : undefined
                      }
                      onDismiss={() => {
                        setSendError(null);
                        setSavedPendingReply(null);
                      }}
                    />
                  </div>
                )}

                <form
                  onSubmit={handleFormSubmit}
                  className="flex flex-col gap-2.5 sm:flex-row sm:items-end"
                >
                  <div className="flex-1">
                    <label htmlFor="chat-message-input" className="sr-only">
                      Ask a research question
                    </label>
                    <textarea
                      id="chat-message-input"
                      rows={2}
                      value={draft}
                      disabled={isSending || isCreatingConvo}
                      onChange={(e) => setDraft(e.target.value)}
                      onKeyDown={handleTextareaKeyDown}
                      placeholder="Ask a research question (Enter to send, Shift+Enter for new line)…"
                      className="w-full resize-none rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:cursor-not-allowed disabled:bg-slate-100"
                    />
                  </div>
                  <Button
                    type="submit"
                    variant="primary"
                    size="md"
                    loading={isSending}
                    disabled={isSending || isCreatingConvo || !draft.trim()}
                    leftIcon={<SendHorizontal className="h-4 w-4" />}
                    className="sm:shrink-0"
                  >
                    {isSending ? "Sending…" : "Send"}
                  </Button>
                </form>
              </div>
            </div>
          </Card>
        </section>

        <CitationInspector
          citation={selectedCitation}
          onClose={() => setSelectedCitation(null)}
        />
      </div>

      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete conversation?"
        description={
          deleteTarget
            ? `Are you sure you want to delete "${deleteTarget.title}"? This removes ${deleteTarget.message_count} messages and their stored citations. Indexed documents and chunks are preserved.`
            : ""
        }
        confirmLabel="Delete conversation"
        confirmVariant="danger"
        loading={isDeletingConvo}
        onConfirm={() => void handleConfirmDeleteConversation()}
        onCancel={() => {
          if (!isDeletingConvo) {
            setDeleteTarget(null);
          }
        }}
      />
    </AppLayout>
  );
}
