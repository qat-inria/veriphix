"""Patterns delegated by the Client to the Server."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, cast

from graphix import Pattern, Plane, StandardizedPattern
from graphix.command import BaseM, CommandKind

if TYPE_CHECKING:
    from collections.abc import Mapping

    from graphix import Command, Measurement, OpenGraph
    from graphix.command import CommandType

    type Node = int
    type InputNode = int
    type MeasuredNode = int
    type OutputNode = int
    type Domain = frozenset[MeasuredNode]  # Measured nodes whose outcomes determine a correction


@dataclass(frozen=True)
class DelegablePattern:
    """Client-side description of a delegable computation, with the view sent to the Server.

    Only :attr:`public` is sent to the Server. The other attributes are derived
    from the standardized pattern and remain on the Client side.

    Attributes
    ----------
    pattern : StandardizedPattern
        The standardized pattern of the computation.

    Raises
    ------
    ValueError
        If a measurement of ``pattern`` is not in the ``XY`` plane.
    """

    pattern: StandardizedPattern

    def __post_init__(self) -> None:
        """Check that every measurement is in the ``XY`` plane."""
        _check_all_measurements_in_xy(self.measurements)

    @classmethod
    def from_pattern(cls, pattern: Pattern) -> DelegablePattern:
        """Standardize ``pattern`` and wrap it.

        Standardization absorbs the intermediate corrections into the measurement
        domains, so that corrections only remain on output nodes.

        Parameters
        ----------
        pattern : Pattern
            The pattern to delegate.

        Returns
        -------
        DelegablePattern
            The delegable pattern.

        Raises
        ------
        ValueError
            If a measurement of ``pattern`` is not in the ``XY`` plane.
        """
        return cls(StandardizedPattern.from_pattern(pattern))

    @cached_property
    def public(self) -> Pattern:
        """Pattern executed by the Server.

        It is the space-optimal form of :attr:`pattern` in which measurements carry
        neither angle nor domains and corrections are removed.
        """
        public = Pattern(self.pattern.input_nodes)
        for cmd in self.pattern.to_space_optimal_pattern():
            match cmd.kind:
                case CommandKind.X | CommandKind.Z:
                    if cmd.node not in set(self.pattern.output_nodes):
                        raise RuntimeError("Correction command found on non-output node.")
                case CommandKind.M:
                    public.add(cast("CommandType", BaseM(node=cmd.node)))
                case _:
                    public.add(cmd)
        public.reorder_output_nodes(self.pattern.output_nodes)
        return public

    @cached_property
    def open_graph(self) -> OpenGraph[Measurement]:
        """Open graph of :attr:`pattern`."""
        return self.pattern.to_opengraph()

    @cached_property
    def measurements(self) -> Mapping[MeasuredNode, Command.M]:
        """Measurement command of each measured node."""
        return {cmd.node: cmd for cmd in self.pattern.m_list}

    @property
    def x_byproducts(self) -> Mapping[OutputNode, Domain]:
        """Domain of the ``X`` correction of each corrected output node."""
        return self.pattern.x_dict

    @property
    def z_byproducts(self) -> Mapping[OutputNode, Domain]:
        """Domain of the ``Z`` correction of each corrected output node."""
        return self.pattern.z_dict


def _check_all_measurements_in_xy(measurements: Mapping[MeasuredNode, Command.M]) -> None:
    for cmd_m in measurements.values():
        plane = cmd_m.measurement.to_bloch().plane
        if plane != Plane.XY:
            raise ValueError(
                f"UBQC only works for measurements in plane XY: {cmd_m.node} is measured in plane {plane.name}."
            )
