from __future__ import annotations

from math import isclose
from typing import TYPE_CHECKING

import numpy as np
import pytest
from graphix import BasicStates, PauliMeasurement
from stim import PauliString

from tests.test_protocol import generate_test
from tests.test_secrets import ALL_FLAGS
from veriphix import BQPComp, Client, ObservableEstimation, VerificationProtocol
from veriphix.outcome import ProtocolOutcome
from veriphix.task import preprocess_pattern

if TYPE_CHECKING:
    from graphix import Pattern, PlanarState
    from numpy.random import Generator

    from veriphix.blind.secrets import SecretFlags


class TestTask:
    @pytest.mark.parametrize("observable", ["XZ", "_Y", "Z_"])
    def test_preprocess_pattern(self, observable: str, fx_bell_state_pattern: Pattern) -> None:
        """Test that output nodes are measured in the basis of their Pauli and that only non-identity ones are kept."""
        pattern = fx_bell_state_pattern
        classical_pattern, output_nodes = preprocess_pattern(pattern, PauliString(observable))

        expected_output_nodes = []
        number_z_meas = 0
        for node, p in zip(pattern.output_nodes, observable, strict=True):
            match p:
                case "X" | "Y":
                    expected_output_nodes.append(node)
                case "Z":
                    number_z_meas += 1
                    expected_output_nodes.append(max(pattern.output_nodes) + number_z_meas)

        assert classical_pattern.output_nodes == []
        assert output_nodes == expected_output_nodes
        measurements = {cmd.node: cmd.measurement for cmd in classical_pattern.measurement_commands().values()}
        for node, p in zip(pattern.output_nodes, observable, strict=True):
            match p:
                case "X" | "_" | "Z":
                    assert measurements[node] == PauliMeasurement.X
                case "Y":
                    assert measurements[node] == PauliMeasurement.Y

    @pytest.mark.parametrize(
        ("comp_results", "expected"),
        [([True, False, False], False), ([True, True, False], True), ([True, True, False, False], False)],
    )
    def test_bqp_aggregate(self, comp_results: list[bool], expected: bool, fx_bell_state_pattern: Pattern) -> None:
        """Test that the decision is the majority vote, a tie being rejected."""
        assert BQPComp(fx_bell_state_pattern, index=0).aggregate(np.array(comp_results)) == expected

    def test_observable_estimation_analyze(self, fx_bell_state_pattern: Pattern) -> None:
        """Test that each round returns the eigenvalue ``(-1)^p`` of the parity ``p`` of its outcomes."""
        task = ObservableEstimation(fx_bell_state_pattern, PauliString("ZZ"), eps=0.1)
        bs = np.array([[False, False], [True, False], [True, True]])
        assert task.analyze(bs).tolist() == [1, -1, 1]

    def test_extract_computation_results(self, fx_bell_state_pattern: Pattern) -> None:
        """Test that the outcomes of the output nodes are extracted from computation rows only."""
        task = ObservableEstimation(fx_bell_state_pattern, PauliString("ZZ"), eps=0.1)
        nodes = sorted(task.pattern.nodes())
        mapping = {node: col for col, node in enumerate(nodes)}
        table = np.zeros((4, len(nodes)), dtype=bool)
        table[:, [mapping[node] for node in task.output_nodes]] = [
            [False, False],
            [True, True],
            [True, False],
            [True, True],
        ]
        outcome = ProtocolOutcome(table, {2: generate_test()}, mapping)
        assert task.extract_computation_results(outcome).tolist() == [1, 1, 1]

    # TODO: discuss where this test should sit. Either here or in a test_oe.py to check the full workflow
    @pytest.mark.parametrize("flags", ALL_FLAGS)
    @pytest.mark.parametrize(
        ("input_state", "pstring", "expected_outcome"),
        [
            (BasicStates.ZERO, PauliString("X"), 1.0),
            (BasicStates.ZERO, PauliString("-X"), -1.0),
            (BasicStates.ZERO, PauliString("Y"), 0.0),
            (BasicStates.ZERO, PauliString("-Y"), 0.0),
            (BasicStates.PLUS, PauliString("Z"), 1.0),
            (BasicStates.PLUS, PauliString("-Z"), -1.0),
            (BasicStates.ZERO, PauliString("Z"), 0.0),
            (BasicStates.ZERO, PauliString("-Z"), 0.0),
        ],
    )
    def test_OE_hadamard(
        self,
        fx_rng: Generator,
        flags: SecretFlags,
        fx_hadamard_pattern: Pattern,
        input_state: PlanarState,
        pstring: PauliString,
        expected_outcome: float,
    ) -> None:
        """Test that the observable estimation for all single-qubit Paulis works as expected on a simple hadamard pattern with different inputs.
        Some results are deterministic, some are not. Precision is not assessed and the number of samples set manually.
        """
        pattern = fx_hadamard_pattern

        client = Client(flags)
        protocol = VerificationProtocol(n_comp=1000, n_test=10)
        input_states = [input_state for _ in pattern.input_nodes]

        task = ObservableEstimation(pattern, observable=pstring, eps=1e-1)
        outcome = client.run_protocol(task, protocol, input_states, rng=fx_rng)

        assert protocol.decide(outcome, threshold=0)

        # CAUTION: current implementation is independent of task.eps
        # Here we manually chose `n_comp` to match the required eps.
        exp_val = task.aggregate_computation_results(outcome)
        assert isclose(exp_val, expected_outcome, abs_tol=task.eps)


# class TestVBOE:
#     @pytest.mark.parametrize("flags", ALL_FLAGS)
#     @pytest.mark.parametrize(
#         ("input_state", "string"), [(BasicStates.ZERO, PauliString("X")), (BasicStates.PLUS, PauliString("Z"))]
#     )
#     def test_deterministic_OE(
#         self, input_state: BasicStates, string: PauliString, fx_rng: Generator, flags: SecretFlags
#     ) -> None:
#         "test OE in deterministic cases"

#         client = Client(flags)
#         protocol = VerificationProtocol(n_comp=20, n_test=10, strategy=FK12())

#         pattern = generate_hadamard_pattern()
#         task = ObservableEstimation(pattern, observable=string, eps=1e-3)
#         print(task.pattern)
#         input_state = [input_state for _ in pattern.input_nodes]  # PLUS
#         outcome = client.run_protocol(task, protocol, input_state, rng=fx_rng)
#         assert protocol.decide(outcome, threshold=0)

#         oe_result = task.aggregate_computation_results(outcome)
#         assert isclose(oe_result, 1.0)

#     @pytest.mark.parametrize("flags", ALL_FLAGS)
#     def test_probabilistic_OE(self, fx_rng: Generator, flags: SecretFlags) -> None:
#         "test OE in statistical cases"

#         client = Client(flags)
#         protocol = VerificationProtocol(n_comp=500, n_test=10, strategy=FK12())

#         pattern = generate_hadamard_pattern()
#         task = ObservableEstimation(pattern, observable=PauliString("X"), eps=1e-3)
#         print(task.pattern)
#         input_state = [BasicStates.PLUS for _ in pattern.input_nodes]
#         outcome = client.run_protocol(task, protocol, input_state, rng=fx_rng)
#         assert protocol.decide(outcome, threshold=0)

#         oe_result = task.aggregate_computation_results(outcome)
#         # a bit ad-hoc por now
#         assert isclose(oe_result, 0, abs_tol=0.11)


# # TODO
# # test multiple Z in the string and othe rpostprocessing issues
