"""Delegate module."""

from __future__ import annotations

from veriphix.delegate.delegate import Runnable, Runner, delegate
from veriphix.delegate.measure import ComputationMeasurements, DelegateMeasureMethod, FixedMeasurements
from veriphix.delegate.prepare import DelegatePrepareMethod

__all__ = [
    "ComputationMeasurements",
    "DelegateMeasureMethod",
    "DelegatePrepareMethod",
    "FixedMeasurements",
    "Runnable",
    "Runner",
    "delegate",
]
