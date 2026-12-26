"""Domain-specific exception and warning hierarchy for project-sound.

Design pattern:
- Distinguish invalid physical inputs (InvalidPhysicsInputError) from valid inputs
  for which a physical phenomenon does not occur (NoShadowZoneError), and from
  extrapolations outside empirical standard envelopes (PhysicsValidityWarning).
"""

from __future__ import annotations


class AcousticSimulationError(Exception):
    """Base class for all errors raised by project-sound."""


class InvalidPhysicsInputError(AcousticSimulationError, ValueError):
    """Raised when an input parameter is NaN, infinite, or physically impossible."""

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason
        super().__init__(f"Invalid physical input '{name}': {reason}")


class NoShadowZoneError(AcousticSimulationError, RuntimeError):
    """Raised when a shadow-zone calculation is requested under non-shadowing conditions."""


class PhysicsValidityWarning(UserWarning):
    """Issued when inputs are computable but fall outside a standard's published validity range."""
