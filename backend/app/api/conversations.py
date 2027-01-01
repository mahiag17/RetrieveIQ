"""Conversation and message history REST API endpoints for RetrieveIQ."""

from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, Path as ApiPath, Query, status
from sqlalchemy.orm import Session

from app.agent.grader import BaseEvidenceGrader
from app.agent.rewriter import BaseQueryRewriter
from app.api.dependencies import (
    get_citation_verifier,
    get_current_user,
    get_evidence_grader,
    get_llm,
    get_query_rewriter,
    get_retrieval_dispatcher,
)
from app.api.schemas import (
    ConversationCreateRequest,
    ConversationDeleteResponse,
    ConversationListResponse,
    ConversationResponse,
    ConversationTurnResponse,
    ErrorResponse,
    MessageCitationResponse,
    MessageCreateRequest,
    MessageListResponse,
    MessageResponse,
)
from app.citations.verifier import CitationVerifier
from app.db.models import User
from app.db.session import get_db
from app.llm.base import BaseLLM
from app.retrieval.dispatcher import RetrievalDispatcher
from app.services.conversations import (
    AgentConfigurationError,
    AgentProviderError,
    AgentProviderTemporaryError,
    AgentRetrievalError,
    CitationVerificationFailedError,
    ConversationDatabaseError,
    ConversationNotFoundError,
    InvalidMessageRoleError,
    MessageNotFoundError,
    create_conversation,
    delete_conversation,
    generate_conversation_turn,
    get_conversation_details,
    get_conversation_message,
    list_conversation_messages,
    list_conversations,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _to_message_response(item: dict) -> MessageResponse:
    return MessageResponse(
        id=item["id"],
        conversation_id=item["conversation_id"],
        role=item["role"],
        content=item["content"],
        client_message_id=item.get("client_message_id"),
        citations=[MessageCitationResponse(**cit) for cit in item["citations"]],
        created_at=item["created_at"],
    )


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new conversation",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        503: {"model": ErrorResponse, "description": "Database unavailable while creating conversation."},
    },
)
def create_conversation_endpoint(
    payload: ConversationCreateRequest | None = Body(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationResponse:
    """Create a conversation owned by the authenticated user."""
    title = payload.title if payload is not None else None
    try:
        record = create_conversation(db, user_id=current_user.id, title=title)
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to create conversation.",
        ) from exc
    return ConversationResponse(**record)


@router.get(
    "",
    response_model=ConversationListResponse,
    summary="List conversations for the active user",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        503: {"model": ErrorResponse, "description": "Database unavailable while listing conversations."},
    },
)
def list_conversations_endpoint(
    limit: int = Query(default=20, ge=1, le=100, description="Page size (1–100)."),
    offset: int = Query(default=0, ge=0, description="Number of conversations to skip."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationListResponse:
    """Return paginated conversations ordered by most recently updated."""
    try:
        items, total = list_conversations(
            db,
            user_id=current_user.id,
            limit=limit,
            offset=offset,
        )
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to list conversations.",
        ) from exc
    return ConversationListResponse(
        items=[ConversationResponse(**item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationResponse,
    summary="Retrieve details for a single conversation",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Conversation not found or not owned by active user."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching conversation."},
    },
)
def get_conversation_endpoint(
    conversation_id: UUID = ApiPath(..., description="Conversation UUID."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationResponse:
    """Return metadata and message count for a conversation owned by the active user."""
    try:
        record = get_conversation_details(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to retrieve conversation.",
        ) from exc
    return ConversationResponse(**record)


@router.delete(
    "/{conversation_id}",
    response_model=ConversationDeleteResponse,
    summary="Delete a conversation and cascade its messages and citations",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Conversation not found or not owned by active user."},
        503: {"model": ErrorResponse, "description": "Database unavailable while deleting conversation."},
    },
)
def delete_conversation_endpoint(
    conversation_id: UUID = ApiPath(..., description="Conversation UUID."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ConversationDeleteResponse:
    """Delete an owned conversation cleanly."""
    try:
        result = delete_conversation(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to delete conversation.",
        ) from exc
    return ConversationDeleteResponse(**result)


@router.get(
    "/{conversation_id}/messages",
    response_model=MessageListResponse,
    summary="Retrieve chronological message history for a conversation",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Conversation not found or not owned by active user."},
        503: {"model": ErrorResponse, "description": "Database unavailable while listing messages."},
    },
)
def list_messages_endpoint(
    conversation_id: UUID = ApiPath(..., description="Conversation UUID."),
    limit: int = Query(default=50, ge=1, le=200, description="Page size (1–200)."),
    offset: int = Query(default=0, ge=0, description="Number of messages to skip."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MessageListResponse:
    """Return ordered messages and persisted citations for an owned conversation."""
    try:
        items, total = list_conversation_messages(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            limit=limit,
            offset=offset,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to list conversation messages.",
        ) from exc

    return MessageListResponse(
        conversation_id=conversation_id,
        items=[_to_message_response(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{conversation_id}/messages/{message_id}",
    response_model=MessageResponse,
    summary="Retrieve a specific message belonging to a conversation",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Conversation or message not found."},
        503: {"model": ErrorResponse, "description": "Database unavailable while fetching message."},
    },
)
def get_message_endpoint(
    conversation_id: UUID = ApiPath(..., description="Conversation UUID."),
    message_id: UUID = ApiPath(..., description="Message UUID."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MessageResponse:
    """Fetch a single message strictly verifying both conversation and user ownership."""
    try:
        item = get_conversation_message(
            db,
            conversation_id=conversation_id,
            message_id=message_id,
            user_id=current_user.id,
        )
    except (ConversationNotFoundError, MessageNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ConversationDatabaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to retrieve conversation message.",
        ) from exc
    return _to_message_response(item)


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationTurnResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a user message and generate a citation-verified agent reply",
    responses={
        401: {"model": ErrorResponse, "description": "Authentication required."},
        404: {"model": ErrorResponse, "description": "Conversation not found or not owned by active user."},
        502: {"model": ErrorResponse, "description": "Upstream LLM failure or strict citation verification failure."},
        503: {"model": ErrorResponse, "description": "Retrieval, LLM rate limit/config, or database unavailable."},
    },
)
def create_message_endpoint(
    payload: MessageCreateRequest,
    conversation_id: UUID = ApiPath(..., description="Conversation UUID."),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    dispatcher: RetrievalDispatcher = Depends(get_retrieval_dispatcher),
    grader: BaseEvidenceGrader = Depends(get_evidence_grader),
    rewriter: BaseQueryRewriter = Depends(get_query_rewriter),
    llm: BaseLLM = Depends(get_llm),
    verifier: CitationVerifier = Depends(get_citation_verifier),
) -> ConversationTurnResponse:
    """Persist user message, run LangGraph research agent, verify citations, and persist reply."""
    try:
        turn = generate_conversation_turn(
            db,
            conversation_id=conversation_id,
            user_id=current_user.id,
            role=payload.role,
            content=payload.content,
            dispatcher=dispatcher,
            grader=grader,
            rewriter=rewriter,
            llm=llm,
            verifier=verifier,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            doc_id=payload.doc_id,
            doc_ids=payload.doc_ids,
            max_retries=payload.max_retries,
            client_message_id=payload.client_message_id,
            retry_message_id=payload.retry_message_id,
        )
    except (ConversationNotFoundError, MessageNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvalidMessageRoleError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ConversationDatabaseError as exc:
        logger.exception(
            "Database failure while handling message request for conversation '%s'.",
            conversation_id,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation database service is unavailable.",
        ) from exc
    except (
        AgentConfigurationError,
        AgentRetrievalError,
        AgentProviderTemporaryError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (AgentProviderError, CitationVerificationFailedError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    citations = [MessageCitationResponse(**cit) for cit in turn["citations"]]
    return ConversationTurnResponse(
        conversation_id=turn["conversation_id"],
        user_message=_to_message_response(turn["user_message"]),
        assistant_message=_to_message_response(turn["assistant_message"]),
        citations=citations,
        abstained=turn["abstained"],
        retrieval_attempts=turn["retrieval_attempts"],
        retry_count=turn["retry_count"],
        evidence_grade=turn["evidence_grade"],
        verification_is_valid=turn["verification_is_valid"],
    )
