"""Verification policies for predicted tool outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class VerificationMode(str, Enum):
    EXACT = "exact"
    JSON = "json"
    PREFIX = "prefix"
    SEMANTIC = "semantic"
    ABSTRACT = "abstract"


@dataclass(frozen=True)
class AbstractToolState:
    """Canonical state supplied to the target in Abstract State Verification.

    ``semantic_payload`` must be JSON-serializable. Its sufficiency for a
    downstream task is an application-level assumption, not inferred here.
    """

    exit_code: int | None
    schema_signature: str
    semantic_payload: Any

    def __post_init__(self) -> None:
        if self.exit_code is not None and type(self.exit_code) is not int:
            raise TypeError("exit_code must be an integer or None")
        if not isinstance(self.schema_signature, str) or not self.schema_signature:
            raise ValueError("schema_signature must be a non-empty string")

    def to_observation(self) -> str:
        return json.dumps(
            {
                "exit_code": self.exit_code,
                "schema_signature": self.schema_signature,
                "semantic_payload": self.semantic_payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def equivalent_to(self, other: "AbstractToolState") -> bool:
        return (
            self.exit_code == other.exit_code
            and self.schema_signature == other.schema_signature
            and VerificationGate._json_equal(self.semantic_payload, other.semantic_payload)
        )


AbstractStateExtractor = Callable[[str], AbstractToolState]


class VerificationGate:
    """Compare predicted and real outputs with an explicit policy.

    ``json`` means type-aware parsed JSON value equality, not JSON Schema
    validation. ``semantic`` requires a caller-supplied Boolean comparator.
    ``abstract`` compares extracted states; the engine must also canonicalize
    both observations to that state before asking the target to continue.
    """

    @staticmethod
    def verify(
        spec_out: str,
        real_out: str,
        mode: str | VerificationMode = VerificationMode.EXACT,
        *,
        semantic_verifier: Callable[[str, str], bool] | None = None,
        abstract_state_extractor: AbstractStateExtractor | None = None,
    ) -> bool:
        try:
            selected = VerificationMode(mode)
        except ValueError:
            return False

        if selected is VerificationMode.EXACT:
            return spec_out == real_out
        if selected is VerificationMode.PREFIX:
            # Empty predictions carry no evidence and must not match every output.
            return bool(spec_out) and real_out.startswith(spec_out)
        if selected is VerificationMode.JSON:
            try:
                speculative = json.loads(spec_out)
                actual = json.loads(real_out)
                return VerificationGate._json_equal(speculative, actual)
            except (json.JSONDecodeError, TypeError):
                return False
        if selected is VerificationMode.SEMANTIC and semantic_verifier is not None:
            try:
                return bool(semantic_verifier(spec_out, real_out))
            except Exception:
                return False
        if selected is VerificationMode.ABSTRACT and abstract_state_extractor is not None:
            try:
                speculative_state = abstract_state_extractor(spec_out)
                actual_state = abstract_state_extractor(real_out)
                if not isinstance(speculative_state, AbstractToolState) or not isinstance(
                    actual_state, AbstractToolState
                ):
                    return False
                # Also validate serialization now, so malformed payloads fail closed.
                speculative_state.to_observation()
                actual_state.to_observation()
                return speculative_state.equivalent_to(actual_state)
            except Exception:
                return False
        return False

    @staticmethod
    def _json_equal(left: object, right: object) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(
                VerificationGate._json_equal(left[key], right[key]) for key in left
            )
        if isinstance(left, list):
            return len(left) == len(right) and all(
                VerificationGate._json_equal(a, b) for a, b in zip(left, right)
            )
        return left == right
