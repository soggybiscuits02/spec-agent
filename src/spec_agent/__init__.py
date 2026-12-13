"""Speculative Tool Execution (STE) primitives for asynchronous agents."""

from .core.engine import SpeculativeAgentEngine, ToolCall
from .core.gate import AdaptiveSpeculationGate, GateDecision
from .core.verifier import AbstractToolState, VerificationGate

__all__ = [
    "AbstractToolState",
    "AdaptiveSpeculationGate",
    "GateDecision",
    "SpeculativeAgentEngine",
    "ToolCall",
    "VerificationGate",
]
__version__ = "0.1.0"
