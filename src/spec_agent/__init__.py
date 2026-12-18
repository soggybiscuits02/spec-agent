"""Speculative Tool Execution (STE) primitives for asynchronous agents."""

from .core.bayesian import BayesianOutcomeModel, GitWorkspaceFingerprint, WorkspaceFingerprint
from .core.budget import EpisodeBudgetController, EpisodeBudgetState
from .core.calibration import CalibrationAuditor
from .core.controller import TurnSpeculationController
from .core.engine import SpeculativeAgentEngine, ToolCall
from .core.gate import AdaptiveSpeculationGate, GateDecision
from .core.prediction import OutcomePrediction
from .core.verifier import AbstractToolState, VerificationGate

__all__ = [
    "AbstractToolState",
    "AdaptiveSpeculationGate",
    "BayesianOutcomeModel",
    "CalibrationAuditor",
    "EpisodeBudgetController",
    "EpisodeBudgetState",
    "GateDecision",
    "GitWorkspaceFingerprint",
    "OutcomePrediction",
    "SpeculativeAgentEngine",
    "ToolCall",
    "TurnSpeculationController",
    "VerificationGate",
    "WorkspaceFingerprint",
]
__version__ = "0.4.0"
