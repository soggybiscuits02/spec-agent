"""Speculative Tool Execution (STE) primitives for asynchronous agents."""

from .core.engine import SpeculativeAgentEngine, ToolCall
from .core.verifier import VerificationGate

__all__ = ["SpeculativeAgentEngine", "ToolCall", "VerificationGate"]
__version__ = "0.1.0"
