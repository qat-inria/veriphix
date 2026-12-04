from __future__ import annotations

from math import isclose
from typing import TYPE_CHECKING

import numpy as np
import pytest
from graphix import BasicStates, Circuit, Pattern, PauliMeasurement
from stim import PauliString

from tests.test_protocol import generate_test
from tests.test_secrets import ALL_FLAGS
from veriphix import BQPComp, Client, ObservableEstimation, VerificationProtocol
from veriphix.outcome import ProtocolOutcome
from veriphix.task import preprocess_pattern

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.blind.secrets import SecretFlags


def generate_bell_state_pattern() -> Pattern:
    """Pattern of a two-qubit circuit, with two output nodes."""
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit.transpile().pattern


def generate_hadamard_pattern() -> Pattern:
    """Pattern of a two-qubit circuit, with two output nodes."""
    circuit = Circuit(1)
    circuit.h(0)
    return circuit.transpile().pattern


class TestTask:
    @pytest.mark.parametrize("observable", ["XZ", "_Y", "Z_"])
    def test_preprocess_pattern(self, observable: str) -> None:
        """Test that output nodes are measured in the basis of their Pauli and that only non-identity ones are kept."""
        pattern = generate_bell_state_pattern()
        classical_pattern, output_nodes = preprocess_pattern(pattern, PauliString(observable))
        assert classical_pattern.output_nodes == []
        assert output_nodes == [node for node, p in zip(pattern.output_nodes, observable, strict=True) if p != "_"]
        measurements = {cmd.node: cmd.measurement for cmd in classical_pattern.measurement_commands().values()}
        for node, p in zip(pattern.output_nodes, observable, strict=True):
            assert measurements[node] == getattr(PauliMeasurement, "X" if p == "_" else p)

    @pytest.mark.parametrize(
        ("comp_results", "expected"),
        [([True, False, False], False), ([True, True, False], True), ([True, True, False, False], False)],
    )
    def test_bqp_aggregate(self, comp_results: list[bool], expected: bool) -> None:
        """Test that the decision is the majority vote, a tie being rejected."""
        assert BQPComp(generate_bell_state_pattern(), index=0).aggregate(np.array(comp_results)) == expected

    def test_observable_estimation_analyze(self) -> None:
        """Test that each round returns the eigenvalue ``(-1)^p`` of the parity ``p`` of its outcomes."""
        task = ObservableEstimation(generate_bell_state_pattern(), PauliString("ZZ"), eps=0.1)
        bs = np.array([[False, False], [True, False], [True, True]])
        assert task.analyze(bs).tolist() == [1, -1, 1]

    def test_extract_computation_results(self) -> None:
        """Test that the outcomes of the output nodes are extracted from computation rows only."""
        task = ObservableEstimation(generate_bell_state_pattern(), PauliString("ZZ"), eps=0.1)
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

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_OE_hadamard(self, fx_rng: Generator, flags: SecretFlags) -> None:
        client = Client(flags)
        protocol = VerificationProtocol(n_comp=1000, n_test=0)
        pattern = generate_hadamard_pattern()
        input_state = [BasicStates.ZERO for _ in pattern.input_nodes]

        for obs, result in [("X", 1.0), ("Y", 0.0), ("-X", -1.0), ("-Y", 0.0)]:
            task = ObservableEstimation(pattern, observable=PauliString(obs), eps=1e-1)
            assert task.observable.sign in (-1, 1)

            outcome = client.run_protocol(task, protocol, input_state, rng=fx_rng)
            # outcomes_by_round = outcome.outcome_table[:, task.output_nodes].astype(np.int8).flatten()
            # print(f"{outcomes_by_round=}")
            # eigvals_by_round = task.extract_computation_results(outcome)
            # print(f"{eigvals_by_round=}")

            # CAUTION: current implementation is independent of task.eps
            # Here we manually chose `n_comp` to match the required eps.
            exp_val = task.aggregate_computation_results(outcome)
            assert isclose(exp_val, result, abs_tol=task.eps)
