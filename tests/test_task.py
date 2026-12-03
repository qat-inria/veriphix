from __future__ import annotations

import numpy as np
import pytest
from graphix import Circuit, Pattern, PauliMeasurement
from stim import PauliString

from veriphix import BQPComp, ObservableEstimation
from veriphix.task import preprocess_pattern
from veriphix.verify.protocol import ProtocolOutcome

from .test_protocol import generate_test


def generate_pattern() -> Pattern:
    """Pattern of a two-qubit circuit, with two output nodes."""
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit.transpile().pattern


class TestTask:
    @pytest.mark.parametrize("observable", ["XZ", "_Y", "Z_"])
    def test_preprocess_pattern(self, observable: str) -> None:
        """Test that output nodes are measured in the basis of their Pauli and that only non-identity ones are kept."""
        pattern = generate_pattern()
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
        assert BQPComp(generate_pattern(), index=0).aggregate(np.array(comp_results)) == expected

    def test_observable_estimation_analyze(self) -> None:
        """Test that each round returns the eigenvalue ``(-1)^p`` of the parity ``p`` of its outcomes."""
        task = ObservableEstimation(generate_pattern(), PauliString("ZZ"), eps=0.1)
        bs = np.array([[False, False], [True, False], [True, True]])
        assert task.analyze(bs).tolist() == [1, -1, 1]

    def test_extract_computation_results(self) -> None:
        """Test that the outcomes of the output nodes are extracted from computation rows only."""
        task = ObservableEstimation(generate_pattern(), PauliString("ZZ"), eps=0.1)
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
