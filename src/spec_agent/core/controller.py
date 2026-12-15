"""Shared decision and verification primitives for engine and proxy turns.

The engine and HTTP proxy have different I/O and commit semantics, so this
controller deliberately owns only their common policy seam: gate decisions,
branch-width selection, ordered candidate verification, and canonical equality.
Protocol adapters remain responsible for parsing and committing histories.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .synthesizer import SummaryCandidates

from .gate import AdaptiveSpeculationGate, GateDecision
from .prediction import OutcomePrediction
from .verifier import VerificationGate, VerificationMode

T = TypeVar("T")


class TurnSpeculationController:
    """Centralize policy operations shared by proxy and engine turns."""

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
        verifier: VerificationGate,
        predicted: str,
        actual: str,
        mode: str | VerificationMode,
        **kwargs,
    ) -> bool:
        return verifier.verify(predicted, actual, mode=mode, **kwargs)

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

    @staticmethod
    def canonical_match(predicted: str, actual: str, canonicalize: Callable[[str], str]) -> bool:
        """Compare normalized observations using the caller's explicit policy."""
        try:
            return canonicalize(predicted) == canonicalize(actual)
        except Exception:
            return False
