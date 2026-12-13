"""Speculative Tool Execution (STE) primitives for asynchronous agents."""

from .core.engine import SpeculativeAgentEngine, ToolCall
from .core.gate import AdaptiveSpeculationGate, GateDecision
from .core.verifier import VerificationGate

__all__ = [
    "AdaptiveSpeculationGate",
    "GateDecision",
    "SpeculativeAgentEngine",
    "ToolCall",
    "VerificationGate",
]
__version__ = "0.1.0"
