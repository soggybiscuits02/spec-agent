"""Shared decision and verification primitives for engine and proxy turns.

The engine and HTTP proxy have different I/O and commit semantics, so this
controller deliberately owns only their common policy seam: gate decisions,
branch-width selection, ordered candidate verification, and canonical equality.
Protocol adapters remain responsible for parsing and committing histories.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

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
    def canonical_match(predicted: str, actual: str, canonicalize: Callable[[str], str]) -> bool:
        """Compare normalized observations using the caller's explicit policy."""
        try:
            return canonicalize(predicted) == canonicalize(actual)
        except Exception:
            return False
