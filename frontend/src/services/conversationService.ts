import { apiDelete, apiGet, apiPost } from "@/services/apiClient";
import type {
  ConversationCreateRequest,
  ConversationDeleteResponse,
  ConversationDetail,
  ConversationListResponse,
  ConversationTurnRequest,
  ConversationTurnResponse,
  Message,
  MessageListResponse,
} from "@/types/conversation";

const AGENT_TURN_TIMEOUT_MS = 90_000;

export function createConversation(
  payload?: ConversationCreateRequest,
  options?: { signal?: AbortSignal },
): Promise<ConversationDetail> {
  const body =
    payload?.title && payload.title.trim()
      ? { title: payload.title.trim() }
      : undefined;
  return apiPost<ConversationDetail>("/conversations", body, {
    signal: options?.signal,
  });
}

export function listConversations(
  params: { limit?: number; offset?: number; signal?: AbortSignal } = {},
): Promise<ConversationListResponse> {
  return apiGet<ConversationListResponse>("/conversations", {
    query: {
      limit: params.limit ?? 20,
      offset: params.offset ?? 0,
    },
    signal: params.signal,
  });
}

export function getConversation(
  conversationId: string,
  options?: { signal?: AbortSignal },
): Promise<ConversationDetail> {
  return apiGet<ConversationDetail>(
    `/conversations/${encodeURIComponent(conversationId)}`,
    { signal: options?.signal },
  );
}

export function deleteConversation(
  conversationId: string,
  options?: { signal?: AbortSignal },
): Promise<ConversationDeleteResponse> {
  return apiDelete<ConversationDeleteResponse>(
    `/conversations/${encodeURIComponent(conversationId)}`,
    { signal: options?.signal },
  );
}

export function listMessages(
  conversationId: string,
  params: { limit?: number; offset?: number; signal?: AbortSignal } = {},
): Promise<MessageListResponse> {
  return apiGet<MessageListResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      query: {
        limit: params.limit ?? 50,
        offset: params.offset ?? 0,
      },
      signal: optionsSignal(params.signal),
    },
  );
}

function optionsSignal(signal?: AbortSignal): AbortSignal | undefined {
  return signal;
}

export function getMessage(
  conversationId: string,
  messageId: string,
  options?: { signal?: AbortSignal },
): Promise<Message> {
  return apiGet<Message>(
    `/conversations/${encodeURIComponent(conversationId)}/messages/${encodeURIComponent(messageId)}`,
    { signal: options?.signal },
  );
}

export function sendMessage(
  conversationId: string,
  payload: ConversationTurnRequest,
  options?: { signal?: AbortSignal },
): Promise<ConversationTurnResponse> {
  const requestBody: ConversationTurnRequest = {
    role: "user",
    content: payload.content.trim(),
  };

  if (payload.top_k !== undefined && payload.top_k !== null) {
    requestBody.top_k = payload.top_k;
  }
  if (payload.candidate_k !== undefined && payload.candidate_k !== null) {
    requestBody.candidate_k = payload.candidate_k;
  }
  if (payload.doc_id !== undefined && payload.doc_id !== null && payload.doc_id.trim()) {
    requestBody.doc_id = payload.doc_id.trim();
  }
  if (payload.max_retries !== undefined && payload.max_retries !== null) {
    requestBody.max_retries = payload.max_retries;
  }
  if (
    payload.client_message_id !== undefined &&
    payload.client_message_id !== null &&
    payload.client_message_id.trim()
  ) {
    requestBody.client_message_id = payload.client_message_id.trim();
  }
  if (
    payload.retry_message_id !== undefined &&
    payload.retry_message_id !== null &&
    payload.retry_message_id.trim()
  ) {
    requestBody.retry_message_id = payload.retry_message_id.trim();
  }

  return apiPost<ConversationTurnResponse>(
    `/conversations/${encodeURIComponent(conversationId)}/messages`,
    requestBody,
    {
      signal: options?.signal,
      timeoutMs: AGENT_TURN_TIMEOUT_MS,
    },
  );
}
