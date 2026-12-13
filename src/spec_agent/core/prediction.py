"""Outcome prediction primitives for bounded multi-branch speculation."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OutcomePrediction:
    """One possible tool observation and its posterior probability.

    Probabilities need not sum to one: residual mass represents outcomes the
    predictor did not enumerate. The engine never treats the listed set as
    exhaustive; a real result matching no branch takes the correction path.
    """

    output: str
    probability: float
    posterior_variance: float | None = None
    posterior_concentration: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.output, str):
            raise TypeError("predicted outcome output must be a string")
        if (self.posterior_variance is None) != (self.posterior_concentration is None):
            raise ValueError("posterior variance and concentration must be supplied together")
        if self.posterior_variance is not None:
            if not math.isfinite(self.posterior_variance) or self.posterior_variance < 0:
                raise ValueError("posterior_variance must be finite and non-negative")
            if (
                self.posterior_concentration is None
                or not math.isfinite(self.posterior_concentration)
                or self.posterior_concentration <= 0
            ):
                raise ValueError("posterior_concentration must be finite and positive")
