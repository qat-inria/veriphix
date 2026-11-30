from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphix.clifford import Clifford
from graphix.fundamentals import Sign
from graphix.measurements import BlochMeasurement, Measurement, toggle_outcome
from graphix.simulator import MeasureMethod
from typing_extensions import override

if TYPE_CHECKING:
    from graphix.command import BaseM, Command
    from graphix.measurements import Outcome

    from veriphix.secrets import Secrets
    from veriphix.client import Node


@dataclass
class DelegateMeasureMethod(MeasureMethod):
    secrets: Secrets
    m_cmd_mapping: dict[Node, Command.M] | None
    results: dict[int, Outcome] = dataclasses.field(default_factory=dict)

    @override
    def describe_measurement(self, cmd: BaseM) -> BlochMeasurement:
        secret_angle = self.secrets.theta[cmd.node]
        if self.m_cmd_mapping is not None:  # Computation round
            m_cmd = self.m_cmd_mapping[cmd.node]

            # Extract signals and compute the angle for the computation
            s_signal = sum(self.results[j] for j in m_cmd.s_domain) % 2
            t_signal = sum(self.results[j] for j in m_cmd.t_domain) % 2
            measurement = m_cmd.measurement
            if s_signal:
                measurement = measurement.clifford(Clifford.X)
            if t_signal:
                measurement = measurement.clifford(Clifford.Z)

            bloch = measurement.to_bloch()
            # Compensate the blinding inside the measurement angle: the `a` encryption
            # flips the angle sign (it commutes the X Pauli through the measurement)
            # and the `theta` encryption is added back via `secret_angle`.

            phase = Sign.minus_if(cmd.node in self.secrets.a)
            angle = phase * bloch.angle + secret_angle
            return BlochMeasurement(angle, bloch.plane)

        return Measurement.XY(secret_angle)  # Test round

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
