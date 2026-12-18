"""Shared decision and verification primitives for engine and proxy turns.

The engine and HTTP proxy have different I/O and commit semantics, so this
controller deliberately owns only their common policy seam: gate decisions,
branch-width selection, ordered candidate verification, and canonical equality.
Protocol adapters remain responsible for parsing and committing histories.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from .synthesizer import SummaryCandidates

from .gate import AdaptiveSpeculationGate, GateDecision
from .prediction import OutcomePrediction
from .verifier import AbstractStateExtractor, VerificationGate, VerificationMode

T = TypeVar("T")


class ObservationVerifier(Protocol):
    """Callable policy interface shared by engine and proxy integrations."""

    def verify(
        self,
        predicted: str,
        actual: str,
        mode: str | VerificationMode = VerificationMode.EXACT,
        *,
        semantic_verifier: Callable[[str, str], bool] | None = None,
        abstract_state_extractor: AbstractStateExtractor | None = None,
    ) -> bool: ...


class TurnSpeculationController:
    """Shared verification policy seam with adapter-specific lifecycle hooks.

    Pass the same controller instance to ``SpeculativeAgentEngine`` and
    ``OpenAIChatCompletionsProxy`` to make both use one verifier strategy.
    The adapters retain their different IO, tool-execution, and commit rules.
    Custom verifier instances must be safe for concurrent invocation when used
    by the asynchronous proxy.
    """

    def __init__(self, verifier: ObservationVerifier | None = None) -> None:
        self.verifier: ObservationVerifier = (
            verifier if verifier is not None else VerificationGate()
        )
        if not callable(getattr(self.verifier, "verify", None)):
            raise TypeError("verifier must provide a callable verify method")

    def evaluate(self, gate: AdaptiveSpeculationGate, tool_name: str) -> GateDecision:
        return gate.evaluate(tool_name)

    def choose_branch_width(
        self,
        gate: AdaptiveSpeculationGate,
        tool_name: str,
        outcomes: Sequence[OutcomePrediction],
        **kwargs,
    ) -> GateDecision:
        return gate.choose_branch_width(tool_name, outcomes, **kwargs)

    def verify(
        self,
        predicted: str,
        actual: str,
        mode: str | VerificationMode = VerificationMode.EXACT,
        **kwargs,
    ) -> bool:
        """Apply the configured verifier; malformed/custom failures abstain."""
        try:
            return self.verifier.verify(predicted, actual, mode=mode, **kwargs) is True
        except Exception:
            return False

    @staticmethod
    def first_match(
        candidates: Sequence[T], actual: str, matches: Callable[[T, str], bool]
    ) -> int | None:
        """Return the first candidate index that verifies against the observation."""
        for index, candidate in enumerate(candidates):
            if matches(candidate, actual):
                return index
        return None

    @staticmethod
    def counterfactual_predictions(
        candidates: Sequence[SummaryCandidates],
        *,
        transition_confidence: float,
        max_branches: int,
    ) -> list[OutcomePrediction]:
        """Convert explicit summary hypotheses into capped branch predictions.

        ``transition_confidence`` is caller policy, not learned calibration.
        The candidate is usable only through the caller's strict observation
        canonicalizer and ordinary verifier.
        """
        if not 0.5 < transition_confidence <= 1.0:
            raise ValueError("transition_confidence must be in (0.5, 1]")
        if type(max_branches) is not int or not 1 <= max_branches <= 2:
            raise ValueError("counterfactual max_branches must be 1 or 2")
        if not candidates:
            return []
        first = candidates[0]
        predictions = [OutcomePrediction(first.predicted_pass_summary, transition_confidence)]
        if max_branches == 2 and transition_confidence < 1.0:
            predictions.append(
                OutcomePrediction(first.previous_failure_output, 1.0 - transition_confidence)
            )
        return predictions

    def canonical_match(
        self,
        predicted: str,
        actual: str,
        canonicalize: Callable[[str], str],
        *,
        mode: str | VerificationMode = VerificationMode.EXACT,
        **kwargs,
    ) -> bool:
        """Normalize both observations, then apply the shared verifier policy."""
        try:
            normalized_predicted = canonicalize(predicted)
            normalized_actual = canonicalize(actual)
            if not isinstance(normalized_predicted, str) or not isinstance(normalized_actual, str):
                return False
        except Exception:
            return False
        return self.verify(normalized_predicted, normalized_actual, mode=mode, **kwargs)
