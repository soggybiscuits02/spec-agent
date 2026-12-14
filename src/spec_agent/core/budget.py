"""Deterministic per-episode speculative-work admission and lockout."""

from __future__ import annotations

import math
from enum import Enum
from threading import RLock


class EpisodeBudgetState(str, Enum):
    ACTIVE = "active"
    SEQUENTIAL_LOCKOUT = "sequential_lockout"


class EpisodeBudgetController:
    """Reserve worst-case speculative branch/token work before launch.

    Token reservations are enforceable only when the target adapter applies the
    same per-continuation completion-token cap to each request. The controller
    conservatively reserves ``branches * max_tokens_per_branch`` and never
    refunds reservations. This bounds candidate generation requested by a
    compliant endpoint; it cannot bound opaque provider-side billing or work
    after a remote abort request. Wall-clock threshold is a lockout trigger,
    not a hard bound on a step already in flight.
    """

    def __init__(
        self,
        *,
        max_wasted_continuation_tokens: int | None = None,
        max_aborted_branches: int | None = None,
        max_consecutive_misses: int | None = None,
        max_speculative_wall_clock_overshoot_ms: float | None = None,
    ) -> None:
        integer_limits = (
            max_wasted_continuation_tokens,
            max_aborted_branches,
            max_consecutive_misses,
        )
        if any(value is not None and (type(value) is not int or value < 0) for value in integer_limits):
            raise ValueError("episode integer budgets must be non-negative integers")
        if (
            max_speculative_wall_clock_overshoot_ms is not None
            and (
                not math.isfinite(max_speculative_wall_clock_overshoot_ms)
                or max_speculative_wall_clock_overshoot_ms < 0
            )
        ):
            raise ValueError("wall-clock budget must be finite and non-negative")
        self.max_wasted_continuation_tokens = max_wasted_continuation_tokens
        self.max_aborted_branches = max_aborted_branches
        self.max_consecutive_misses = max_consecutive_misses
        self.max_speculative_wall_clock_overshoot_ms = max_speculative_wall_clock_overshoot_ms
        self.state = EpisodeBudgetState.ACTIVE
        self.lockout_reason: str | None = None
        self.reserved_branches = 0
        self.in_flight_branches = 0
        self.wasted_branches = 0
        self.reserved_wasted_tokens = 0
        self.consecutive_misses = 0
        self.misses = 0
        self.hits = 0
        self.wall_clock_overshoot_ms = 0.0
        self._lock = RLock()

    @property
    def locked_out(self) -> bool:
        return self.state is EpisodeBudgetState.SEQUENTIAL_LOCKOUT

    def _lockout(self, reason: str) -> None:
        self.state = EpisodeBudgetState.SEQUENTIAL_LOCKOUT
        if self.lockout_reason is None:
            self.lockout_reason = reason

    def admissible_branch_count(
        self,
        requested: int,
        *,
        max_tokens_per_branch: int | None,
    ) -> int:
        """Return a conservative branch cap, latching if no safe capacity remains."""
        if type(requested) is not int:
            raise ValueError("requested branch count must be an integer")
        if requested < 1:
            return 0
        if max_tokens_per_branch is not None and (
            type(max_tokens_per_branch) is not int or max_tokens_per_branch < 1
        ):
            raise ValueError("max_tokens_per_branch must be a positive integer when provided")
        with self._lock:
            if self.locked_out:
                return 0
            if self.max_consecutive_misses == 0:
                self._lockout("consecutive miss budget is zero")
                return 0
            if self.max_speculative_wall_clock_overshoot_ms == 0:
                self._lockout("wall-clock overshoot budget is zero")
                return 0
            allowed = requested
            if self.max_aborted_branches is not None:
                if self.wasted_branches >= self.max_aborted_branches:
                    self._lockout("aborted branch budget exhausted")
                    return 0
                allowed = min(
                    allowed,
                    self.max_aborted_branches - self.wasted_branches - self.in_flight_branches,
                )
            if self.max_wasted_continuation_tokens is not None:
                if max_tokens_per_branch is None or max_tokens_per_branch < 1:
                    self._lockout("token budget requires a target-enforced per-branch token cap")
                    return 0
                token_remaining = self.max_wasted_continuation_tokens - self.reserved_wasted_tokens
                allowed = min(allowed, token_remaining // max_tokens_per_branch)
            if allowed <= 0:
                if (
                    self.max_aborted_branches is not None
                    and self.wasted_branches < self.max_aborted_branches
                    and self.wasted_branches + self.in_flight_branches >= self.max_aborted_branches
                ):
                    # Capacity is temporarily occupied by active turns; a hit may
                    # release it, so do not latch the episode yet.
                    return 0
                self._lockout("speculative branch/token budget exhausted")
                return 0
            return allowed

    def reserve(
        self,
        branches: int,
        *,
        max_tokens_per_branch: int | None,
    ) -> bool:
        """Atomically reserve worst-case discarded branch and completion-token work."""
        if type(branches) is not int or branches < 1:
            raise ValueError("branches must be a positive integer")
        with self._lock:
            if self.admissible_branch_count(
                branches, max_tokens_per_branch=max_tokens_per_branch
            ) < branches:
                return False
            token_reservation = 0
            if self.max_wasted_continuation_tokens is not None:
                assert max_tokens_per_branch is not None
                token_reservation = branches * max_tokens_per_branch
                if self.reserved_wasted_tokens + token_reservation > self.max_wasted_continuation_tokens:
                    self._lockout("speculative token budget exhausted")
                    return False
            self.reserved_branches += branches
            self.in_flight_branches += branches
            self.reserved_wasted_tokens += token_reservation
            if (
                self.max_wasted_continuation_tokens is not None
                and self.reserved_wasted_tokens >= self.max_wasted_continuation_tokens
            ):
                self._lockout("speculative token budget reserved")
            return True

    def record_outcome(
        self,
        *,
        verified: bool,
        wall_clock_overshoot_ms: float = 0.0,
    ) -> None:
        """Record a completed speculative step and latch on a configured threshold."""
        if not math.isfinite(wall_clock_overshoot_ms) or wall_clock_overshoot_ms < 0:
            raise ValueError("wall_clock_overshoot_ms must be finite and non-negative")
        with self._lock:
            if verified:
                self.hits += 1
                self.consecutive_misses = 0
            else:
                self.misses += 1
                self.consecutive_misses += 1
            if not verified:
                self.wall_clock_overshoot_ms += wall_clock_overshoot_ms
            if (
                self.max_consecutive_misses is not None
                and self.consecutive_misses >= self.max_consecutive_misses
            ):
                self._lockout("consecutive miss budget reached")
            if (
                self.max_speculative_wall_clock_overshoot_ms is not None
                and self.wall_clock_overshoot_ms >= self.max_speculative_wall_clock_overshoot_ms
            ):
                self._lockout("cumulative miss wall-clock threshold reached")
            if (
                self.max_aborted_branches is not None
                and self.wasted_branches >= self.max_aborted_branches
            ):
                self._lockout("aborted branch budget reached")
            if (
                self.max_wasted_continuation_tokens is not None
                and self.reserved_wasted_tokens >= self.max_wasted_continuation_tokens
            ):
                self._lockout("speculative token budget reached")

    def record_wasted_branches(self, branches: int) -> None:
        """Record candidate branches discarded or locally cancelled after reservation."""
        if type(branches) is not int or branches < 0:
            raise ValueError("branches must be a non-negative integer")
        with self._lock:
            if branches > self.in_flight_branches:
                raise ValueError("wasted branches cannot exceed in-flight reservations")
            self.wasted_branches += branches
            self.in_flight_branches -= branches
            if (
                self.max_aborted_branches is not None
                and self.wasted_branches >= self.max_aborted_branches
            ):
                self._lockout("aborted branch budget reached")

    def release_branches(self, branches: int) -> None:
        """Release reserved branches that completed without being aborted."""
        if type(branches) is not int or branches < 0:
            raise ValueError("released branches must be a non-negative integer")
        with self._lock:
            if branches > self.in_flight_branches:
                raise ValueError("released branches cannot exceed in-flight reservations")
            self.in_flight_branches -= branches

    def settle_branches(self, reserved: int, wasted: int) -> None:
        """Settle one completed speculative request against its reservation."""
        if type(reserved) is not int or type(wasted) is not int or not 0 <= wasted <= reserved:
            raise ValueError("invalid branch settlement")
        with self._lock:
            if reserved > self.in_flight_branches:
                raise ValueError("settled branches cannot exceed in-flight reservations")
            self.in_flight_branches -= reserved
            self.wasted_branches += wasted
            if (
                self.max_aborted_branches is not None
                and self.wasted_branches >= self.max_aborted_branches
            ):
                self._lockout("aborted branch budget reached")

    def lockout(self, reason: str) -> None:
        with self._lock:
            self._lockout(reason)

    def reset(self) -> None:
        """Operator reset starts a fresh episode and clears the latched counters."""
        with self._lock:
            self.state = EpisodeBudgetState.ACTIVE
            self.lockout_reason = None
            self.reserved_branches = 0
            self.in_flight_branches = 0
            self.wasted_branches = 0
            self.reserved_wasted_tokens = 0
            self.consecutive_misses = 0
            self.misses = 0
            self.hits = 0
            self.wall_clock_overshoot_ms = 0.0

    def metrics(self) -> dict[str, int | float | str | None]:
        with self._lock:
            return {
                "state": self.state.value,
                "lockout_reason": self.lockout_reason,
                "reserved_branches": self.reserved_branches,
                "in_flight_branches": self.in_flight_branches,
                "wasted_branches": self.wasted_branches,
                "reserved_wasted_tokens": self.reserved_wasted_tokens,
                "max_aborted_branches": self.max_aborted_branches,
                "max_wasted_continuation_tokens": self.max_wasted_continuation_tokens,
                "consecutive_misses": self.consecutive_misses,
                "misses": self.misses,
                "hits": self.hits,
                "wall_clock_overshoot_ms": self.wall_clock_overshoot_ms,
                "max_speculative_wall_clock_overshoot_ms": self.max_speculative_wall_clock_overshoot_ms,
            }
