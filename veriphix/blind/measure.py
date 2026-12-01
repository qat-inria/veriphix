from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphix.clifford import Clifford
from graphix.fundamentals import Sign
from graphix.measurements import BlochMeasurement, Measurement, toggle_outcome
from graphix.simulator import MeasureMethod
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Mapping

    from graphix.command import BaseM, Command
    from graphix.measurements import Outcome

    from veriphix.blind.secrets import Secrets
    from veriphix.client import MeasuredNode, Node


class MeasurementPlan(ABC):
    """A description of the unblinded measurements of a given round.

    Blinding is performed by the MeasureMethod.
    """

    @abstractmethod
    def measurement(self, node: MeasuredNode, results: Mapping[Node, Outcome]) -> Measurement:
        """Return the unblinded measurement of ``node``.

        Parameters
        ----------
        node : MeasuredNode
            The node about to be measured.
        results : Mapping[Node, Outcome]
            The decoded outcomes of the nodes measured so far.

        Returns
        -------
        Measurement
            The measurement to perform on ``node``, before blinding.
        """


@dataclass(frozen=True)
class ComputationMeasurements(MeasurementPlan):
    """Measurements of a computation round: the pattern's measurements, adapted to past outcomes.

    Attributes
    ----------
    m_cmds : Mapping[MeasuredNode, Command.M]
        The measurement commands of the private pattern.
    """

    m_cmds: Mapping[MeasuredNode, Command.M]

    @override
    def measurement(self, node: MeasuredNode, results: Mapping[Node, Outcome]) -> Measurement:
        m_cmd = self.m_cmds[node]
        measurement = m_cmd.measurement
        if sum(results[j] for j in m_cmd.s_domain) % 2:
            measurement = measurement.clifford(Clifford.X)
        if sum(results[j] for j in m_cmd.t_domain) % 2:
            measurement = measurement.clifford(Clifford.Z)
        return measurement


@dataclass(frozen=True)
class FixedMeasurements(MeasurementPlan):
    """Measure every node with the same measurement, regardless of past outcomes.

    Attributes
    ----------
    fixed : Measurement
        The measurement applied to every node. Test rounds use the default
        ``X`` measurement, the basis in which traps are checked.
    """

    fixed: Measurement = Measurement.X

    @override
    def measurement(self, node: MeasuredNode, results: Mapping[Node, Outcome]) -> Measurement:
        return self.fixed


@dataclass
class DelegateMeasureMethod(MeasureMethod):
    """Blind the measurements of a :class:`MeasurementPlan` and decode the Server's outcomes.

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
        bloch = self.plan.measurement(cmd.node, self.results).to_bloch()
        # Compensate the blinding inside the measurement angle: the `a` encryption
        # flips the angle sign (it commutes the X Pauli through the measurement)
        # and the `theta` encryption is added back.
        phase = Sign.minus_if(cmd.node in self.secrets.a)
        return BlochMeasurement(phase * bloch.angle + self.secrets.theta[cmd.node], bloch.plane)

    @override
    def measurement_outcome(self, node: int) -> Outcome:
        raise NotImplementedError("Server cannot have access to measurement results.")

    @override
    def store_measurement_outcome(self, node: int, result: Outcome) -> None:
        # The Server returns the outcome of the *blinded* measurement; the Client
        # decrypts it with `xor r xor a_N` before storing it. `r` is the
        # one-time-pad applied to every node and `a_N` is the X encryption
        # propagated from the neighbours' `a` secrets.
        if node in self.secrets.decoding_r:
            result = toggle_outcome(result)
        self.results[node] = result
