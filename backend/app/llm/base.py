"""Abstract LLM interface and error types for RetrieveIQ answer generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.retrieval.dense import RetrievedPassage


class LLMError(RuntimeError):
    """Raised when answer generation fails due to provider or response errors."""


class LLMConfigurationError(LLMError):
    """Raised when required LLM credentials or settings are missing/invalid."""


class BaseLLM(ABC):
    """Abstract base class for grounded research-paper answer generators."""

    @abstractmethod
    def generate_answer(
        self,
        question: str,
        passages: Sequence[RetrievedPassage],
    ) -> str:
        """Generate a grounded, inline-cited answer from retrieved passages."""
