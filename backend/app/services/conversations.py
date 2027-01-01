"""Conversation and message history service with guest-user ownership scoping."""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.agent.grader import BaseEvidenceGrader, EvidenceGradingResult
from app.agent.graph import create_agent_workflow
from app.agent.rewriter import BaseQueryRewriter
from app.agent.state import (
    DEFAULT_AGENT_CANDIDATE_K,
    DEFAULT_AGENT_TOP_K,
    DEFAULT_MAX_RETRIES,
    create_initial_state,
)
from app.citations.verifier import CitationVerificationError, CitationVerifier
from app.db.models import Citation, Conversation, Document, DocumentChunk, Message, User
from app.llm.base import BaseLLM, LLMConfigurationError, LLMError
from app.retrieval.dense import RetrievedPassage
from app.retrieval.dispatcher import RetrievalDispatcher, RetrievalDispatcherError, RetrievalMethod
from app.retrieval.tenant import (
    document_access_filter,
    normalize_document_filters,
    parse_tenant_user_id,
)

logger = logging.getLogger(__name__)

GUEST_USER_EMAIL = "guest@retrieveiq.local"
GUEST_USER_PASSWORD_HASH = "!disabled-guest-account!"
DEFAULT_CONVERSATION_TITLE = "New Conversation"
DEFAULT_HISTORY_WINDOW = 4
DEFAULT_HISTORY_MSG_MAX_CHARS = 400
_RATE_LIMIT_OR_TEMP_RE = re.compile(
    r"(\b(?:429|502|503|504)\b|resource_exhausted|rate[_\s-]*limit|quota|"
    r"too many requests|service unavailable|unavailable|timed out|timeout)",
    re.IGNORECASE,
)


ALLOWED_MESSAGE_ROLES = frozenset({"user", "assistant", "system"})


class ConversationServiceError(RuntimeError):
    """Base exception for conversation and message management errors."""


class ConversationNotFoundError(ConversationServiceError):
    """Raised when a conversation is missing or not owned by the active user."""


class MessageNotFoundError(ConversationServiceError):
    """Raised when a message is missing or belongs to a different conversation."""


class InvalidMessageRoleError(ConversationServiceError, ValueError):
    """Raised when a message role is outside supported model values."""


class ConversationDatabaseError(ConversationServiceError):
    """Raised when a PostgreSQL transaction fails cleanly after rollback."""


class AgentConfigurationError(ConversationServiceError):
    """Raised when Gemini/agent configuration (e.g. API key) is missing."""


class AgentRetrievalError(ConversationServiceError):
    """Raised when the retrieval backend fails during agent execution."""


class AgentProviderTemporaryError(ConversationServiceError):
    """Raised on temporary LLM rate-limit (429), 503, or timeout failures."""


class AgentProviderError(ConversationServiceError):
    """Raised on non-temporary upstream LLM provider failures."""


class CitationVerificationFailedError(ConversationServiceError):
    """Raised when citation verification rejects the generated assistant answer."""


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _next_monotonic_message_timestamp(db: Session, conversation_id: uuid.UUID) -> datetime:
    """Ensure sequential API messages receive strictly increasing timestamps."""
    now = datetime.now(timezone.utc)
    try:
        latest = db.execute(
            select(func.max(Message.created_at)).where(
                Message.conversation_id == conversation_id
            )
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while computing message timestamp for conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc
    if latest is None:
        return now
    latest_utc = _normalize_utc(latest)
    if now <= latest_utc:
        return latest_utc + timedelta(microseconds=1)
    return now


def _harden_guest_user_record(db: Session, guest: User) -> User:
    """Ensure a legacy guest User record is non-loginable and disabled in place."""
    needs_update = (
        bool(guest.is_active)
        or guest.role != "guest"
        or guest.password_hash != GUEST_USER_PASSWORD_HASH
    )
    if not needs_update:
        return guest

    result = db.execute(
        update(User)
        .where(
            User.id == guest.id,
            or_(
                User.is_active.is_(True),
                User.role != "guest",
                User.password_hash != GUEST_USER_PASSWORD_HASH,
            ),
        )
        .values(
            is_active=False,
            role="guest",
            password_hash=GUEST_USER_PASSWORD_HASH,
            token_version=func.coalesce(User.token_version, 0) + 1,
        )
    )
    if (result.rowcount or 0) > 0:
        db.commit()
    else:
        db.rollback()
    db.refresh(guest)
    return guest


def harden_legacy_guest_user(
    db: Session,
    *,
    email: str = GUEST_USER_EMAIL,
) -> User | None:
    """Harden an existing legacy guest User row in place without creating one."""
    try:
        existing = db.execute(
            select(User).where(User.email == email)
        ).scalar_one_or_none()
        if existing is None:
            return None
        return _harden_guest_user_record(db, existing)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database failure while hardening legacy guest user record.")
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc


def get_or_create_guest_user(
    db: Session,
    *,
    email: str = GUEST_USER_EMAIL,
) -> User:
    """Return the disabled legacy guest User row, hardening existing records safely."""
    try:
        existing = db.execute(
            select(User).where(User.email == email)
        ).scalar_one_or_none()
        if existing is not None:
            return _harden_guest_user_record(db, existing)

        guest = User(
            email=email,
            password_hash=GUEST_USER_PASSWORD_HASH,
            is_active=False,
            role="guest",
        )
        db.add(guest)
        db.commit()
        db.refresh(guest)
        return guest
    except IntegrityError:
        db.rollback()
        try:
            existing_after_race = db.execute(
                select(User).where(User.email == email)
            ).scalar_one_or_none()
        except SQLAlchemyError as exc:
            logger.exception("Database failure while resolving guest user record after integrity conflict.")
            raise ConversationDatabaseError(
                "Conversation database service is unavailable."
            ) from exc
        if existing_after_race is not None:
            return _harden_guest_user_record(db, existing_after_race)
        raise
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database failure while resolving guest user record.")
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc


def _get_owned_conversation(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
) -> Conversation:
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        convo = db.execute(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.user_id == resolved_user_id,
            )
        ).scalar_one_or_none()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while verifying ownership of conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc
    if convo is None:
        raise ConversationNotFoundError(
            f"Conversation '{conversation_id}' was not found."
        )
    return convo


def create_conversation(
    db: Session,
    *,
    user_id: uuid.UUID | str,
    title: str | None = None,
) -> dict[str, Any]:
    """Create and persist a new conversation owned by ``user_id``."""
    resolved_user_id = parse_tenant_user_id(user_id)
    resolved_title = (
        title.strip()[:255]
        if isinstance(title, str) and title.strip()
        else DEFAULT_CONVERSATION_TITLE
    )
    now = datetime.now(timezone.utc)
    conversation = Conversation(
        user_id=resolved_user_id,
        title=resolved_title,
        created_at=now,
        updated_at=now,
    )
    try:
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database failure while creating conversation.")
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    return {
        "id": conversation.id,
        "user_id": conversation.user_id,
        "title": conversation.title,
        "message_count": 0,
        "created_at": conversation.created_at,
        "updated_at": conversation.updated_at,
    }


def list_conversations(
    db: Session,
    *,
    user_id: uuid.UUID | str,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Return paginated conversations owned by ``user_id`` with message counts."""
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        total = int(
            db.execute(
                select(func.count(Conversation.id)).where(
                    Conversation.user_id == resolved_user_id
                )
            ).scalar_one()
        )

        rows = db.execute(
            select(
                Conversation,
                func.count(Message.id).label("message_count"),
            )
            .outerjoin(Message, Conversation.id == Message.conversation_id)
            .where(Conversation.user_id == resolved_user_id)
            .group_by(Conversation.id)
            .order_by(
                Conversation.updated_at.desc(),
                Conversation.created_at.desc(),
                Conversation.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        ).all()
    except SQLAlchemyError as exc:
        logger.exception("Database failure while listing conversations.")
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    items = [
        {
            "id": convo.id,
            "user_id": convo.user_id,
            "title": convo.title,
            "message_count": int(msg_count or 0),
            "created_at": convo.created_at,
            "updated_at": convo.updated_at,
        }
        for convo, msg_count in rows
    ]
    return items, total


def get_conversation_details(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
) -> dict[str, Any]:
    """Return single conversation metadata and message count scoped to ``user_id``."""
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        row = db.execute(
            select(
                Conversation,
                func.count(Message.id).label("message_count"),
            )
            .outerjoin(Message, Conversation.id == Message.conversation_id)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == resolved_user_id,
            )
            .group_by(Conversation.id)
        ).one_or_none()
    except SQLAlchemyError as exc:
        logger.exception(
            "Database failure while retrieving conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    if row is None:
        raise ConversationNotFoundError(
            f"Conversation '{conversation_id}' was not found."
        )

    convo, msg_count = row
    return {
        "id": convo.id,
        "user_id": convo.user_id,
        "title": convo.title,
        "message_count": int(msg_count or 0),
        "created_at": convo.created_at,
        "updated_at": convo.updated_at,
    }


def delete_conversation(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
) -> dict[str, Any]:
    """Delete an owned conversation and cascade messages and citations."""
    resolved_user_id = parse_tenant_user_id(user_id)
    convo = _get_owned_conversation(
        db,
        conversation_id=conversation_id,
        user_id=resolved_user_id,
    )
    try:
        msg_count = int(
            db.execute(
                select(func.count(Message.id)).where(
                    Message.conversation_id == conversation_id
                )
            ).scalar_one()
        )
        db.delete(convo)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while deleting conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    return {
        "id": conversation_id,
        "deleted": True,
        "messages_deleted": msg_count,
    }


def _load_accessible_excerpts_by_chunk_id(
    db: Session,
    *,
    chunk_ids: Sequence[str],
    user_id: uuid.UUID | str,
) -> dict[str, tuple[str, str]]:
    """Load ``(document_title, excerpt)`` only for chunks accessible to ``user_id``."""
    resolved_user_id = parse_tenant_user_id(user_id)
    unique_chunk_ids = list(
        dict.fromkeys(cid for cid in chunk_ids if isinstance(cid, str) and cid)
    )
    if not unique_chunk_ids:
        return {}
    try:
        rows = db.execute(
            select(DocumentChunk.chunk_id, Document.title, DocumentChunk.text)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                DocumentChunk.chunk_id.in_(unique_chunk_ids),
                document_access_filter(resolved_user_id),
            )
        ).all()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database failure while loading accessible citation excerpts.")
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc
    return {
        str(chunk_id): (str(doc_title), str(chunk_text))
        for chunk_id, doc_title, chunk_text in rows
    }


def _serialize_message(
    message: Message,
    *,
    db: Session | None = None,
    user_id: uuid.UUID | str | None = None,
    accessible_excerpts: Mapping[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    ordered_citations = sorted(
        message.citations,
        key=lambda c: (
            c.citation_number is None,
            int(c.citation_number) if c.citation_number is not None else 0,
            _normalize_utc(c.created_at),
            str(c.id),
        ),
    )
    resolved_excerpts: Mapping[str, tuple[str, str]]
    if accessible_excerpts is not None:
        resolved_excerpts = accessible_excerpts
    else:
        resolved_user_id = parse_tenant_user_id(user_id)
        if not ordered_citations:
            resolved_excerpts = {}
        else:
            if db is None:
                raise ValueError(
                    "Database session is required to load tenant-scoped citation excerpts."
                )
            resolved_excerpts = _load_accessible_excerpts_by_chunk_id(
                db,
                chunk_ids=[cit.chunk_id for cit in ordered_citations],
                user_id=resolved_user_id,
            )

    citations_payload: list[dict[str, Any]] = []
    for cit in ordered_citations:
        accessible = resolved_excerpts.get(cit.chunk_id)
        if accessible is not None:
            document_title, excerpt = accessible
        else:
            document_title = cit.doc_id
            excerpt = None
        citations_payload.append(
            {
                "id": cit.id,
                "citation_number": cit.citation_number,
                "chunk_id": cit.chunk_id,
                "doc_id": cit.doc_id,
                "document_title": document_title,
                "page": int(cit.page),
                "excerpt": excerpt,
                "created_at": cit.created_at,
            }
        )

    return {
        "id": message.id,
        "conversation_id": message.conversation_id,
        "role": message.role,
        "content": message.content,
        "client_message_id": message.client_message_id,
        "citations": citations_payload,
        "created_at": message.created_at,
    }


def list_conversation_messages(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Return chronological paginated message history for an owned conversation."""
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        _get_owned_conversation(
            db,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
        )

        total = int(
            db.execute(
                select(func.count(Message.id)).where(
                    Message.conversation_id == conversation_id
                )
            ).scalar_one()
        )

        messages = (
            db.execute(
                select(Message)
                .options(selectinload(Message.citations))
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at.asc(), Message.id.asc())
                .limit(limit)
                .offset(offset)
            )
            .scalars()
            .all()
        )
    except ConversationNotFoundError:
        raise
    except SQLAlchemyError as exc:
        logger.exception(
            "Database failure while listing messages for conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc
    accessible_excerpts = _load_accessible_excerpts_by_chunk_id(
        db,
        chunk_ids=[cit.chunk_id for msg in messages for cit in msg.citations],
        user_id=resolved_user_id,
    )
    return [
        _serialize_message(m, accessible_excerpts=accessible_excerpts)
        for m in messages
    ], total


def get_conversation_message(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    user_id: uuid.UUID | str,
) -> dict[str, Any]:
    """Fetch a single message strictly verifying both user and conversation ownership."""
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        _get_owned_conversation(
            db,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
        )

        message = (
            db.execute(
                select(Message)
                .options(selectinload(Message.citations))
                .where(
                    Message.id == message_id,
                    Message.conversation_id == conversation_id,
                )
            )
            .scalars()
            .one_or_none()
        )
    except ConversationNotFoundError:
        raise
    except SQLAlchemyError as exc:
        logger.exception(
            "Database failure while retrieving message '%s' in conversation '%s'.",
            message_id,
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc
    if message is None:
        raise MessageNotFoundError(
            f"Message '{message_id}' was not found in conversation '{conversation_id}'."
        )
    return _serialize_message(message, db=db, user_id=resolved_user_id)


def _normalize_client_message_id(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _find_message_by_client_id(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
    client_message_id: str,
) -> Message | None:
    resolved_user_id = parse_tenant_user_id(user_id)
    try:
        return (
            db.execute(
                select(Message)
                .join(Conversation, Message.conversation_id == Conversation.id)
                .options(selectinload(Message.citations))
                .where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == resolved_user_id,
                    Message.client_message_id == client_message_id,
                )
            )
            .scalars()
            .one_or_none()
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while looking up message idempotency key for conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc


def create_user_message(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
    role: str,
    content: str,
    client_message_id: str | None = None,
) -> dict[str, Any]:
    """Persist a validated user message without generating assistant responses."""
    resolved_user_id = parse_tenant_user_id(user_id)
    normalized_role = role.strip().lower() if isinstance(role, str) else ""
    if normalized_role not in ALLOWED_MESSAGE_ROLES:
        raise InvalidMessageRoleError(
            f"Unsupported message role {role!r}. Allowed values: {sorted(ALLOWED_MESSAGE_ROLES)}."
        )
    if normalized_role != "user":
        raise InvalidMessageRoleError(
            "Stage 4 message creation accepts role='user' only."
        )

    normalized_client_id = _normalize_client_message_id(client_message_id)
    convo = _get_owned_conversation(
        db,
        conversation_id=conversation_id,
        user_id=resolved_user_id,
    )
    if normalized_client_id is not None:
        existing = _find_message_by_client_id(
            db,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
            client_message_id=normalized_client_id,
        )
        if existing is not None:
            return _serialize_message(existing, db=db, user_id=resolved_user_id)

    msg_ts = _next_monotonic_message_timestamp(db, conversation_id)
    message = Message(
        conversation_id=convo.id,
        role=normalized_role,
        content=content,
        client_message_id=normalized_client_id,
        created_at=msg_ts,
    )
    try:
        db.add(message)
        convo.updated_at = msg_ts
        db.commit()
        db.refresh(message)
    except IntegrityError:
        db.rollback()
        if normalized_client_id is not None:
            raced = _find_message_by_client_id(
                db,
                conversation_id=conversation_id,
                user_id=resolved_user_id,
                client_message_id=normalized_client_id,
            )
            if raced is not None:
                return _serialize_message(raced, db=db, user_id=resolved_user_id)
        logger.exception(
            "Integrity failure while persisting message in conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while persisting message in conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    return {
        "id": message.id,
        "conversation_id": message.conversation_id,
        "role": message.role,
        "content": message.content,
        "client_message_id": message.client_message_id,
        "citations": [],
        "created_at": message.created_at,
    }


def format_agent_question_with_history(
    current_question: str,
    recent_messages: Sequence[Message],
    *,
    max_turns: int = DEFAULT_HISTORY_WINDOW,
    max_chars_per_message: int = DEFAULT_HISTORY_MSG_MAX_CHARS,
) -> str:
    """Format bounded same-conversation history context for follow-up understanding."""
    cleaned_question = current_question.strip()
    if not recent_messages or max_turns <= 0:
        return cleaned_question

    tail = list(recent_messages[-max_turns:])
    lines: list[str] = ["Recent conversation history:"]
    for msg in tail:
        snippet = " ".join(msg.content.split())
        if len(snippet) > max_chars_per_message:
            snippet = snippet[: max_chars_per_message - 3] + "..."
        lines.append(f"{msg.role.capitalize()}: {snippet}")

    lines.append("")
    lines.append(f"Current question: {cleaned_question}")
    return "\n".join(lines)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return chain


def _classify_provider_error(exc: Exception) -> ConversationServiceError | None:
    """Map LLM/provider exceptions (if present in chain) to safe service errors."""
    chain = _iter_exception_chain(exc)
    for item in chain:
        if isinstance(item, LLMConfigurationError):
            return AgentConfigurationError(
                "LLM service is not configured. Set GEMINI_API_KEY in the environment."
            )
    is_llm_chain = any(
        isinstance(item, LLMError) or "llm call failed" in str(item).lower()
        for item in chain
    )
    if not is_llm_chain:
        return None
    for item in chain:
        if isinstance(item, TimeoutError) or _RATE_LIMIT_OR_TEMP_RE.search(str(item)):
            return AgentProviderTemporaryError(
                "Language model service is temporarily busy or unavailable; please retry shortly."
            )
    return AgentProviderError("Failed to generate a response from the language model.")


class _StageErrorRecorder:
    def __init__(self) -> None:
        self.provider_error: ConversationServiceError | None = None

    def capture(self, exc: Exception) -> None:
        mapped = _classify_provider_error(exc)
        if mapped is not None:
            self.provider_error = mapped


class _TrackingGrader(BaseEvidenceGrader):
    def __init__(self, inner: BaseEvidenceGrader, recorder: _StageErrorRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def grade(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> EvidenceGradingResult:
        try:
            return self._inner.grade(question, passages)
        except Exception as exc:
            self._recorder.capture(exc)
            raise


class _TrackingRewriter(BaseQueryRewriter):
    def __init__(self, inner: BaseQueryRewriter, recorder: _StageErrorRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def rewrite(
        self,
        original_question: str,
        current_query: str,
        query_history: Sequence[str],
        grade_reason: str,
    ) -> str:
        try:
            return self._inner.rewrite(
                original_question, current_query, query_history, grade_reason
            )
        except Exception as exc:
            self._recorder.capture(exc)
            raise


class _TrackingLLM(BaseLLM):
    def __init__(self, inner: BaseLLM, recorder: _StageErrorRecorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        try:
            return self._inner.generate_answer(question, passages)
        except Exception as exc:
            self._recorder.capture(exc)
            raise


def generate_conversation_turn(
    db: Session,
    *,
    conversation_id: uuid.UUID,
    user_id: uuid.UUID | str,
    role: str,
    content: str,
    dispatcher: RetrievalDispatcher | Any,
    grader: BaseEvidenceGrader,
    rewriter: BaseQueryRewriter,
    llm: BaseLLM,
    verifier: CitationVerifier,
    top_k: int | None = None,
    candidate_k: int | None = None,
    doc_id: str | None = None,
    doc_ids: Sequence[str] | None = None,
    max_retries: int | None = None,
    history_window: int = DEFAULT_HISTORY_WINDOW,
    client_message_id: str | None = None,
    retry_message_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    """Persist user message, run Phase 7 LangGraph agent, verify & persist reply/citations.

    Failure policy:
    - The validated user message is committed first so the user's question is preserved.
    - When ``retry_message_id`` or ``client_message_id`` resolves to an existing user
      message in the same conversation, no duplicate user row is created (returning an
      already-completed assistant turn if present, or generating only the missing
      assistant reply if incomplete, including legacy rows where ``client_message_id`` is NULL).
    - Retrieval, Gemini/rate-limit, or citation verification failures abort before
      writing any assistant message or citations (no partial assistant state).
    - Assistant message + verified citations are written in a single atomic transaction.
    """
    resolved_user_id = parse_tenant_user_id(user_id)
    normalized_doc_id, normalized_doc_ids = normalize_document_filters(doc_id, doc_ids)
    normalized_client_id = _normalize_client_message_id(client_message_id)

    # 1. Verify ownership and handle optional idempotent replay/retry BEFORE persisting.
    _get_owned_conversation(
        db,
        conversation_id=conversation_id,
        user_id=resolved_user_id,
    )
    existing_user_msg: Message | None = None
    if retry_message_id is not None:
        try:
            retry_target = (
                db.execute(
                    select(Message)
                    .options(selectinload(Message.citations))
                    .where(
                        Message.id == retry_message_id,
                        Message.conversation_id == conversation_id,
                    )
                )
                .scalars()
                .one_or_none()
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception(
                "Database failure while loading retry target message '%s' in conversation '%s'.",
                retry_message_id,
                conversation_id,
            )
            raise ConversationDatabaseError(
                "Conversation database service is unavailable."
            ) from exc

        if retry_target is None:
            raise MessageNotFoundError(
                f"Message '{retry_message_id}' was not found in conversation '{conversation_id}'."
            )
        if retry_target.role != "user":
            raise InvalidMessageRoleError(
                "Only user messages can be retried."
            )
        if (
            normalized_client_id is not None
            and retry_target.client_message_id is not None
            and retry_target.client_message_id != normalized_client_id
        ):
            raise InvalidMessageRoleError(
                "retry_message_id does not match the provided client_message_id."
            )
        existing_user_msg = retry_target
    elif normalized_client_id is not None:
        existing_user_msg = _find_message_by_client_id(
            db,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
            client_message_id=normalized_client_id,
        )

    if existing_user_msg is not None:
        try:
            next_msg = (
                db.execute(
                    select(Message)
                    .options(selectinload(Message.citations))
                    .where(
                        Message.conversation_id == conversation_id,
                        or_(
                            Message.created_at > existing_user_msg.created_at,
                            and_(
                                Message.created_at == existing_user_msg.created_at,
                                Message.id > existing_user_msg.id,
                            ),
                        ),
                    )
                    .order_by(Message.created_at.asc(), Message.id.asc())
                    .limit(1)
                )
                .scalars()
                .first()
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception(
                "Database failure while checking prior turn completion for conversation '%s'.",
                conversation_id,
            )
            raise ConversationDatabaseError(
                "Conversation database service is unavailable."
            ) from exc

        if next_msg is not None and next_msg.role == "assistant":
            replay_excerpts = _load_accessible_excerpts_by_chunk_id(
                db,
                chunk_ids=[
                    cit.chunk_id
                    for msg in (existing_user_msg, next_msg)
                    for cit in msg.citations
                ],
                user_id=resolved_user_id,
            )
            existing_user_dict = _serialize_message(
                existing_user_msg,
                accessible_excerpts=replay_excerpts,
            )
            existing_assistant_dict = _serialize_message(
                next_msg,
                accessible_excerpts=replay_excerpts,
            )
            existing_cits = existing_assistant_dict["citations"]
            abstained = len(existing_cits) == 0 and (
                "insufficient" in existing_assistant_dict["content"].lower()
            )
            return {
                "conversation_id": conversation_id,
                "user_message": existing_user_dict,
                "assistant_message": existing_assistant_dict,
                "citations": existing_cits,
                "abstained": abstained,
                "retrieval_attempts": 0,
                "retry_count": 0,
                "evidence_grade": None,
                "verification_is_valid": True,
            }

        try:
            prior_messages = (
                db.execute(
                    select(Message)
                    .where(
                        Message.conversation_id == conversation_id,
                        or_(
                            Message.created_at < existing_user_msg.created_at,
                            and_(
                                Message.created_at == existing_user_msg.created_at,
                                Message.id < existing_user_msg.id,
                            ),
                        ),
                    )
                    .order_by(Message.created_at.desc(), Message.id.desc())
                    .limit(max(0, int(history_window)))
                )
                .scalars()
                .all()
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception(
                "Database failure while loading prior history for conversation '%s'.",
                conversation_id,
            )
            raise ConversationDatabaseError(
                "Conversation database service is unavailable."
            ) from exc

        prior_chronological = list(reversed(prior_messages))
        user_msg_dict = _serialize_message(
            existing_user_msg,
            db=db,
            user_id=resolved_user_id,
        )
        question_content = existing_user_msg.content
    else:
        try:
            prior_messages = (
                db.execute(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.created_at.desc(), Message.id.desc())
                    .limit(max(0, int(history_window)))
                )
                .scalars()
                .all()
            )
        except SQLAlchemyError as exc:
            db.rollback()
            logger.exception(
                "Database failure while loading prior history for conversation '%s'.",
                conversation_id,
            )
            raise ConversationDatabaseError(
                "Conversation database service is unavailable."
            ) from exc

        prior_chronological = list(reversed(prior_messages))

        # 2. Persist and commit user message first.
        user_msg_dict = create_user_message(
            db,
            conversation_id=conversation_id,
            user_id=resolved_user_id,
            role=role,
            content=content,
            client_message_id=normalized_client_id,
        )
        question_content = content

    # 3. Run Phase 7 LangGraph workflow with bounded same-thread context.
    contextual_question = format_agent_question_with_history(
        question_content,
        prior_chronological,
        max_turns=history_window,
    )
    resolved_top_k = DEFAULT_AGENT_TOP_K if top_k is None else top_k
    resolved_candidate_k = DEFAULT_AGENT_CANDIDATE_K if candidate_k is None else candidate_k
    resolved_max_retries = DEFAULT_MAX_RETRIES if max_retries is None else max_retries

    recorder = _StageErrorRecorder()
    workflow = create_agent_workflow(
        dispatcher=dispatcher,
        grader=_TrackingGrader(grader, recorder),
        rewriter=_TrackingRewriter(rewriter, recorder),
        llm=_TrackingLLM(llm, recorder),
        verifier=verifier,
    )

    try:
        final_state = workflow.invoke(
            create_initial_state(
                contextual_question,
                user_id=resolved_user_id,
                doc_id=normalized_doc_id,
                doc_ids=(
                    list(normalized_doc_ids)
                    if normalized_doc_ids is not None
                    else None
                ),
                retrieval_method=RetrievalMethod.HYBRID_RERANK.value,
                top_k=resolved_top_k,
                candidate_k=resolved_candidate_k,
                max_retries=resolved_max_retries,
            ),
            config={
                "configurable": {
                    "db_session": db,
                    "conversation_id": str(conversation_id),
                    "authenticated_user_id": str(resolved_user_id),
                }
            },
        )
    except RetrievalDispatcherError as exc:
        logger.error("Retrieval failure during conversation turn '%s': %s", conversation_id, exc)
        raise AgentRetrievalError(
            "Retrieval backend is temporarily unavailable."
        ) from exc
    except CitationVerificationError as exc:
        logger.error("Citation verification failure during turn '%s': %s", conversation_id, exc)
        raise CitationVerificationFailedError(
            "Generated response failed citation verification."
        ) from exc
    except Exception as exc:
        if recorder.provider_error is not None:
            raise recorder.provider_error from exc
        mapped = _classify_provider_error(exc)
        if mapped is not None:
            raise mapped from exc
        logger.exception("Unexpected agent error during turn '%s': %s", conversation_id, exc)
        raise AgentProviderError("Failed to process conversation message.") from exc

    # Fail loudly on caught provider errors inside grade/rewrite nodes instead of masking as abstention.
    if recorder.provider_error is not None:
        raise recorder.provider_error

    ver_report = dict(final_state.get("verification_report") or {})
    provenance_valid = bool(ver_report.get("provenance_valid", True))
    abstained_by_verifier = bool(ver_report.get("abstained_by_verifier", False))
    verification_is_valid = bool(ver_report.get("is_valid", True))
    if abstained_by_verifier or not provenance_valid or not verification_is_valid:
        raise CitationVerificationFailedError(
            "Generated response failed strict citation verification and was not saved."
        )

    final_answer = str(final_state.get("final_answer") or "").strip()
    if not final_answer:
        raise CitationVerificationFailedError(
            "Agent returned an empty final answer."
        )

    pool = dict(final_state.get("retrieved_chunk_pool") or {})
    raw_citations = list(final_state.get("citations") or [])
    seen_nums: set[int] = set()
    validated_citations: list[dict[str, Any]] = []
    for cit in raw_citations:
        cit_num = cit.get("citation_number")
        chunk_id = cit.get("chunk_id")
        if (
            isinstance(cit_num, bool)
            or not isinstance(cit_num, int)
            or cit_num < 1
            or cit_num in seen_nums
            or not isinstance(chunk_id, str)
            or chunk_id not in pool
        ):
            raise CitationVerificationFailedError(
                "Citation payload failed provenance invariants before persistence."
            )
        pool_entry = pool[chunk_id]
        if cit.get("doc_id") != pool_entry["doc_id"] or int(cit.get("page", -1)) != int(pool_entry["page"]):
            raise CitationVerificationFailedError(
                "Citation metadata mismatched retrieved chunk before persistence."
            )
        seen_nums.add(cit_num)
        validated_citations.append(
            {
                "citation_number": cit_num,
                "chunk_id": chunk_id,
                "doc_id": pool_entry["doc_id"],
                "document_title": pool_entry["document_title"],
                "page": int(pool_entry["page"]),
            }
        )

    # 4. Atomically persist assistant message + verified citations.
    convo = _get_owned_conversation(
        db,
        conversation_id=conversation_id,
        user_id=resolved_user_id,
    )
    assistant_ts = _next_monotonic_message_timestamp(db, conversation_id)
    assistant_msg = Message(
        conversation_id=convo.id,
        role="assistant",
        content=final_answer,
        created_at=assistant_ts,
    )
    persisted_citations: list[Citation] = []
    try:
        db.add(assistant_msg)
        db.flush()
        for item in validated_citations:
            cit_row = Citation(
                message_id=assistant_msg.id,
                chunk_id=item["chunk_id"],
                doc_id=item["doc_id"],
                page=item["page"],
                citation_number=item["citation_number"],
                created_at=assistant_ts,
            )
            db.add(cit_row)
            persisted_citations.append(cit_row)
        convo.updated_at = assistant_ts
        db.commit()
        db.refresh(assistant_msg)
        for cit_row in persisted_citations:
            db.refresh(cit_row)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception(
            "Database failure while persisting assistant response and citations for conversation '%s'.",
            conversation_id,
        )
        raise ConversationDatabaseError(
            "Conversation database service is unavailable."
        ) from exc

    accessible_excerpts = _load_accessible_excerpts_by_chunk_id(
        db,
        chunk_ids=[item["chunk_id"] for item in validated_citations],
        user_id=resolved_user_id,
    )

    serialized_citations: list[dict[str, Any]] = []
    for cit_row in persisted_citations:
        accessible = accessible_excerpts.get(cit_row.chunk_id)
        if accessible is not None:
            document_title, excerpt = accessible
        else:
            document_title = cit_row.doc_id
            excerpt = None
        serialized_citations.append(
            {
                "id": cit_row.id,
                "citation_number": cit_row.citation_number,
                "chunk_id": cit_row.chunk_id,
                "doc_id": cit_row.doc_id,
                "document_title": document_title,
                "page": int(cit_row.page),
                "excerpt": excerpt,
                "created_at": cit_row.created_at,
            }
        )
    assistant_msg_dict = {
        "id": assistant_msg.id,
        "conversation_id": assistant_msg.conversation_id,
        "role": assistant_msg.role,
        "content": assistant_msg.content,
        "citations": serialized_citations,
        "created_at": assistant_msg.created_at,
    }

    return {
        "conversation_id": convo.id,
        "user_message": user_msg_dict,
        "assistant_message": assistant_msg_dict,
        "citations": serialized_citations,
        "abstained": bool(final_state.get("abstained", False)),
        "retrieval_attempts": len(final_state.get("query_history") or []),
        "retry_count": int(final_state.get("retry_count", 0)),
        "evidence_grade": final_state.get("evidence_grade"),
        "verification_is_valid": verification_is_valid,
    }
