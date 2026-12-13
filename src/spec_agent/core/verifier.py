"""Verification policies for predicted tool outputs."""

from __future__ import annotations

import json
from enum import Enum
from typing import Callable


class VerificationMode(str, Enum):
    EXACT = "exact"
    JSON = "json"
    PREFIX = "prefix"
    SEMANTIC = "semantic"


class VerificationGate:
    """Compare a prediction with the real result using an explicit policy.

    ``json`` means type-aware parsed JSON value equality, not JSON Schema
    validation. ``semantic`` requires an injected comparator and fails closed
    when none is provided. A semantic match is an application policy, not a
    proof that downstream target reasoning receives equivalent inputs.
    """

    @staticmethod
    def verify(
        spec_out: str,
        real_out: str,
        mode: str | VerificationMode = VerificationMode.EXACT,
        *,
        semantic_verifier: Callable[[str, str], bool] | None = None,
    ) -> bool:
        try:
            selected = VerificationMode(mode)
        except ValueError:
            return False

        if selected is VerificationMode.EXACT:
            return spec_out == real_out
        if selected is VerificationMode.PREFIX:
            return real_out.startswith(spec_out)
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
