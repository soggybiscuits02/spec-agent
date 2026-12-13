"""Transactional snapshots for conversation state.

This module tracks Python history snapshots only. It does not capture, restore,
 or mutate a model provider's KV cache; providers can layer a cache adapter on
this transaction boundary when they expose a suitable API.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any


class TransactionState(str, Enum):
    OPEN = "open"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"


@dataclass
class HistoryTransaction:
    transaction_id: int
    snapshot: list[dict[str, Any]]
    state: TransactionState = TransactionState.OPEN


class SpeculativeMemory:
    """Create and resolve isolated history snapshots for one speculative step."""

    def __init__(self) -> None:
        self._next_id = 1

    def begin(self, history: list[dict[str, Any]]) -> HistoryTransaction:
        transaction = HistoryTransaction(self._next_id, deepcopy(history))
        self._next_id += 1
        return transaction

    def commit(self, transaction: HistoryTransaction) -> None:
        self._ensure_open(transaction)
        transaction.state = TransactionState.COMMITTED

    def rollback(self, transaction: HistoryTransaction) -> list[dict[str, Any]]:
        self._ensure_open(transaction)
        transaction.state = TransactionState.ROLLED_BACK
        return deepcopy(transaction.snapshot)

    @staticmethod
    def _ensure_open(transaction: HistoryTransaction) -> None:
        if transaction.state is not TransactionState.OPEN:
            raise RuntimeError(f"transaction {transaction.transaction_id} is {transaction.state.value}")
