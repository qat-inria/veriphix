from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from graphix import PauliMeasurement, Plane
from graphix.command import M
from graphix.fundamentals import ANGLE_PI

from veriphix import Secrets
from veriphix.delegate import DelegateMeasureMethod, FixedMeasurements

if TYPE_CHECKING:
    from graphix.measurements import Outcome

NODE = 0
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
    @pytest.mark.parametrize("test_measurement", [PauliMeasurement.X, PauliMeasurement.Y])
    @pytest.mark.parametrize("a", [True, False], ids=["a", ""])
    @pytest.mark.parametrize("r", [True, False], ids=["r", ""])
    def test_describe_measurement(self, a: bool, r: bool, test_measurement: PauliMeasurement) -> None:
        """Test that the Server receives the angle ``(-1)^a phi + theta + r pi`` in the plane of the planned measurement."""
        test_axis = test_measurement.axis
        test_angle = test_measurement.to_bloch().angle
        secrets = generate_secrets(a, r)
        measure_method = DelegateMeasureMethod(secrets, FixedMeasurements(test_axis))
        blinded = measure_method.describe_measurement(M(node=NODE))
        sign = -1 if NODE in secrets.a else 1
        pi = ANGLE_PI if NODE in secrets.r else 0
        assert blinded.plane == Plane.XY
        assert blinded.angle == pytest.approx(sign * test_angle + THETA + pi)

    @pytest.mark.parametrize("outcome", [0, 1])
    @pytest.mark.parametrize("a", [True, False], ids=["a", "-"])
    @pytest.mark.parametrize("r", [True, False], ids=["r", "-"])
    def test_store_measurement_outcome(self, a: bool, r: bool, outcome: Outcome) -> None:
        """Test that the Server's outcome is flipped if and only if the node is in ``decoding_r``."""
        secrets = generate_secrets(a, r)
        measure_method = DelegateMeasureMethod(secrets, FixedMeasurements())
        measure_method.store_measurement_outcome(NODE, outcome)
        assert measure_method.results[NODE] == outcome ^ (NODE in secrets.decoding_r)
