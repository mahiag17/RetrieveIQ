export type MessageRole = "user" | "assistant" | "system";

export interface ConversationSummary {
  id: string;
  user_id: string;
  title: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export type ConversationDetail = ConversationSummary;

export interface ConversationListResponse {
  items: ConversationSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConversationCreateRequest {
  title?: string | null;
}

export interface ConversationDeleteResponse {
  id: string;
  deleted: boolean;
  messages_deleted: number;
}

export interface MessageCitation {
  id: string;
  citation_number: number | null;
  chunk_id: string;
  doc_id: string;
  document_title: string;
  page: number;
  excerpt: string | null;
  created_at: string;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: MessageRole;
  content: string;
  client_message_id?: string | null;
  citations: MessageCitation[];
  created_at: string;
}

export interface MessageListResponse {
  conversation_id: string;
  items: Message[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConversationTurnRequest {
  role?: "user";
  content: string;
  top_k?: number | null;
  candidate_k?: number | null;
  doc_id?: string | null;
  max_retries?: number | null;
  client_message_id?: string | null;
  retry_message_id?: string | null;
}

export interface ConversationTurnResponse {
  conversation_id: string;
  user_message: Message;
  assistant_message: Message;
  citations: MessageCitation[];
  abstained: boolean;
  retrieval_attempts: number;
  retry_count: number;
  evidence_grade: string | null;
  verification_is_valid: boolean;
}

export interface TurnDiagnostics {
  abstained: boolean;
  retrieval_attempts: number;
  retry_count: number;
  evidence_grade: string | null;
  verification_is_valid: boolean;
}
