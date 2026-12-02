from __future__ import annotations

import pytest
from graphix.command import M
from graphix.fundamentals import Plane
from graphix.measurements import Measurement, Outcome

from veriphix.delegate import ComputationMeasurements, DelegateMeasureMethod, FixedMeasurements
from veriphix.secrets import Secrets

NODE = 0
ANGLE = 0.25
THETA = 0.5


def generate_secrets(a: bool, r: bool) -> Secrets:
    nodes = frozenset({NODE})
    return Secrets(
        r=nodes if r else frozenset(),
        a=nodes if a else frozenset(),
        theta={NODE: THETA},
        decoding_r=nodes if r else frozenset(),
    )


class TestMeasure:
    @pytest.mark.parametrize("s", [0, 1])
    @pytest.mark.parametrize("t", [0, 1])
    def test_computation_measurements(self, s: Outcome, t: Outcome) -> None:
        """Test that the measurement angle is corrected by the parity of the ``s`` and ``t`` domains."""
        m_cmd = M(node=2, measurement=Measurement.XY(ANGLE), s_domain={0}, t_domain={1})
        plan = ComputationMeasurements({2: m_cmd})
        measurement = plan.measurement(2, {0: s, 1: t})
        expected = Measurement.XY(((-1) ** s * ANGLE + t) % 2)
        assert measurement.isclose(expected)

    @pytest.mark.parametrize("a", [True, False], ids=["a", ""])
    @pytest.mark.parametrize("r", [True, False], ids=["r", ""])
    def test_describe_measurement(self, a: bool, r: bool) -> None:
        """Test that the Server receives the angle ``(-1)^a phi + theta`` in the plane of the planned measurement."""
        secrets = generate_secrets(a, r)
        measure_method = DelegateMeasureMethod(secrets, FixedMeasurements(Measurement.XY(ANGLE)))
        blinded = measure_method.describe_measurement(M(node=NODE))
        sign = -1 if NODE in secrets.a else 1
        assert blinded.plane == Plane.XY
        assert blinded.angle == pytest.approx(sign * ANGLE + THETA)

    @pytest.mark.parametrize("outcome", [0, 1])
    @pytest.mark.parametrize("a", [True, False], ids=["a", "-"])
    @pytest.mark.parametrize("r", [True, False], ids=["r", "-"])
    def test_store_measurement_outcome(self, a: bool, r: bool, outcome: Outcome) -> None:
        """Test that the Server's outcome is flipped if and only if the node is in ``decoding_r``."""
        secrets = generate_secrets(a, r)
        measure_method = DelegateMeasureMethod(secrets, FixedMeasurements())
        measure_method.store_measurement_outcome(NODE, outcome)
        assert measure_method.results[NODE] == outcome ^ (NODE in secrets.decoding_r)
