"""Client-side measurement methods for delegated MBQC runs."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphix import Axis, BlochMeasurement, PauliMeasurement
from graphix.simulator import DefaultMeasureMethod
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Mapping

    from graphix import Command
    from graphix.command import BaseM
    from graphix.measurements import Outcome

    from veriphix.pattern import MeasuredNode, Node
    from veriphix.secrets import Secrets

    type MeasurementPlan = ComputationMeasurements | FixedMeasurements  # Unblinded measurements of a round


@dataclass(frozen=True)
class ComputationMeasurements:
    """Measurements of a computation round.

    Each measurement of the private pattern is adapted to the decoded outcomes
    of its ``s`` and ``t`` domains, i.e. conjugated by ``X`` (resp. ``Z``) when
    the parity of the ``s`` (resp. ``t``) domain is odd.

    Attributes
    ----------
    m_cmds : Mapping[MeasuredNode, Command.M]
        The measurement commands of the private pattern.
    """

    m_cmds: Mapping[MeasuredNode, Command.M]


@dataclass(frozen=True)
class FixedMeasurements:
    """Pauli measurement of every node in the same basis, independent of past outcomes.

    This plan is used in test rounds.

    Attributes
    ----------
    basis : Axis, default=Axis.X
        The measurement basis of every node.
    """

    basis: Axis = Axis.X

    @property
    def measurement(self) -> PauliMeasurement:
        """Pauli measurement along :attr:`basis`."""
        return PauliMeasurement(self.basis)


@dataclass
class DelegateMeasureMethod(DefaultMeasureMethod):
    """Measure method in a delegated run.

    It blinds the measurements of a plan (:class:`ComputationMeasurements` or
    :class:`FixedMeasurements`) before they are sent to the Server and decodes
    the outcomes returned by the Server.

    Attributes
    ----------
    secrets : Secrets
        The blinding secrets of the run.
    plan : MeasurementPlan
        The unblinded measurements of the round.
    results : dict[Node, Outcome]
        The decoded outcomes, filled in as the run proceeds.
    """

    secrets: Secrets
    plan: MeasurementPlan
    results: dict[Node, Outcome] = dataclasses.field(default_factory=dict)

    @override
    def describe_measurement(self, cmd: BaseM) -> BlochMeasurement:
        r"""Return the blinded measurement sent to the Server.

        The plane of the planned measurement is kept and its angle :math:`\phi`
        is replaced by :math:`(-1)^a \phi + \theta`, see :meth:`Secrets.blind_angle`.

        Parameters
        ----------
        cmd : BaseM
            The measurement command of the public pattern.

        Returns
        -------
        BlochMeasurement
            The blinded measurement.
        """
        match self.plan:
            case ComputationMeasurements():
                measurement = super().describe_measurement(self.plan.m_cmds[cmd.node])
            case FixedMeasurements():
                measurement = self.plan.measurement

        bloch = measurement.to_bloch()
        blind_angle = self.secrets.blind_angle(cmd.node, bloch.angle)
        return BlochMeasurement(blind_angle, bloch.plane)

    @override
    def measurement_outcome(self, node: int) -> Outcome:
        """Raise an error: the Server has no access to decoded outcomes.

        Parameters
        ----------
        node : int
            The measured node.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("Server cannot have access to measurement results.")

    @override
    def store_measurement_outcome(self, node: int, result: Outcome) -> None:
        """Decode the outcome returned by the Server and store it in :attr:`results`.

        The outcome of the blinded measurement is decoded as ``result ^ r ^ a_N``,
        where ``r`` is the one-time-pad of ``node`` and ``a_N`` the parity of the
        ``a`` secrets of its neighbours, see :meth:`Secrets.decode_outcome`.

        Parameters
        ----------
        node : int
            The measured node.
        result : Outcome
            The outcome returned by the Server.
        """
        self.results[node] = self.secrets.decode_outcome(node, result)
