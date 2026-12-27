import { MessageSquare, Plus, Trash2 } from "lucide-react";
import {
  Button,
  Card,
  EmptyState,
  ErrorBanner,
  LoadingState,
} from "@/components/ui";
import { cn } from "@/lib/utils";
import type { ConversationSummary } from "@/types/conversation";

export interface ConversationSidebarProps {
  conversations: ConversationSummary[];
  total: number;
  activeConversationId: string | null;
  loading: boolean;
  creating: boolean;
  error: string | null;
  onSelectConversation: (conversationId: string) => void;
  onCreateConversation: () => void;
  onRequestDeleteConversation: (conversation: ConversationSummary) => void;
  onRetryLoad: () => void;
  onLoadMore?: () => void;
  loadingMore?: boolean;
}

function formatUpdatedAt(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return parsed.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function ConversationSidebar({
  conversations,
  total,
  activeConversationId,
  loading,
  creating,
  error,
  onSelectConversation,
  onCreateConversation,
  onRequestDeleteConversation,
  onRetryLoad,
  onLoadMore,
  loadingMore = false,
}: ConversationSidebarProps) {
  const hasMore = conversations.length < total;

  return (
    <Card
      title="Conversations"
      description="Saved research threads"
      noPadding
      action={
        <Button
          variant="primary"
          size="sm"
          loading={creating}
          disabled={creating}
          onClick={onCreateConversation}
          leftIcon={<Plus className="h-3.5 w-3.5" />}
        >
          New Chat
        </Button>
      }
    >
      {error && (
        <div className="p-3">
          <ErrorBanner
            title="Could not load conversations"
            message={error}
            onRetry={onRetryLoad}
          />
        </div>
      )}

      {loading && conversations.length === 0 ? (
        <div className="p-4">
          <LoadingState
            mode="skeleton"
            rows={3}
            label="Loading conversations…"
          />
        </div>
      ) : conversations.length === 0 && !error ? (
        <div className="p-4">
          <EmptyState
            icon={<MessageSquare className="h-5 w-5" aria-hidden="true" />}
            title="No conversations yet"
            description="Start a new chat or ask a question to create your first research thread."
          />
        </div>
      ) : (
        <div className="max-h-[28rem] divide-y divide-slate-100 overflow-y-auto lg:max-h-[calc(100vh-14rem)]">
          {conversations.map((convo) => {
            const isActive = convo.id === activeConversationId;
            return (
              <div
                key={convo.id}
                className={cn(
                  "flex items-center justify-between gap-2 px-3.5 py-2.5 transition-colors",
                  isActive
                    ? "bg-indigo-50/80"
                    : "hover:bg-slate-50",
                )}
              >
                <button
                  type="button"
                  onClick={() => onSelectConversation(convo.id)}
                  aria-current={isActive ? "true" : undefined}
                  className="min-w-0 flex-1 text-left focus-visible:outline-none"
                >
                  <p
                    className={cn(
                      "truncate text-xs font-medium",
                      isActive ? "text-indigo-700" : "text-slate-900",
                    )}
                  >
                    {convo.title}
                  </p>
                  <p className="mt-0.5 truncate text-[11px] text-slate-500">
                    {convo.message_count}{" "}
                    {convo.message_count === 1 ? "message" : "messages"} ·{" "}
                    {formatUpdatedAt(convo.updated_at)}
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => onRequestDeleteConversation(convo)}
                  aria-label={`Delete conversation ${convo.title}`}
                  className="shrink-0 rounded p-1.5 text-slate-400 transition-colors hover:bg-rose-50 hover:text-rose-600 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-500"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            );
          })}

          {hasMore && onLoadMore && (
            <div className="p-3 text-center">
              <Button
                variant="outline"
                size="sm"
                loading={loadingMore}
                onClick={onLoadMore}
                className="w-full"
              >
                Load more conversations
              </Button>
            </div>
          )}
        </div>
      )}
    </Card>
  );
}
