from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, override

import networkx as nx
import numpy as np
import pytest
from graphix import Axis, BasicStates
from graphix._linalg import MatGF2
from graphix.random_objects import rand_circuit
from graphix.rng import ensure_rng
from stim import PauliString

from tests.test_vbqc import load_pattern_from_circuit
from veriphix.client import ClientV2
from veriphix.delegate import Runner
from veriphix.task import BQPComp
from veriphix.verify.protocol import TestResult, TrapResult, VerificationProtocol
from veriphix.verify.strategy import (
    FK12,
    Dummyless,
    EnumeratedTestSampler,
    RandomTestSampler,
    RandomTraps,
    Test,
    TestSampler,
    VerificationStrategy,
)

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.verify.strategy import Graph


@dataclass
class CustomTestSampler(TestSampler):
    """A custom test sampler that generates multi-qubit traps of random size.

    Each test consists of a single multi-qubit trap. The trap size is
    drawn uniformly from ``[0, n)`` and the trap nodes are then drawn
    as a uniform subset of that size without replacement (so, unlike
    :class:`RandomTestSampler`, the size-0 / empty trap is possible and
    subsets are not uniformly distributed over all non-empty subsets).
    """

    graph: Graph

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Sample a test with a single uniform-size, uniform-subset trap."""
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        nodes = list(self.graph.nodes)
        n = len(nodes)
        trap_size = rng.integers(n)
        random_nodes = [nodes[i] for i in rng.choice(n, size=trap_size, replace=False)]
        return Test(graph=self.graph, traps=frozenset({frozenset(random_nodes)}), measurement_basis=Axis.X)


class CustomStrategy(VerificationStrategy):
    """Strategy built on :class:`CustomTestSampler`."""

    @override
    def build_sampler(self, graph: Graph, measurement_basis: Axis = Axis.X) -> TestSampler:
        return CustomTestSampler(graph)


class TestStrategies:
    @pytest.mark.parametrize("strategy", (FK12(), Dummyless()))
    def test_enumerated_test_generation(self, fx_rng: Generator, strategy: VerificationStrategy) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        graph: Graph = circuit.transpile().pattern.to_opengraph().graph

        sampler = strategy.build_sampler(graph)
        assert isinstance(sampler, EnumeratedTestSampler)
        assert all(isinstance(test, Test) for test in sampler.tests)

        test = sampler.sample_test(fx_rng)
        assert test in sampler.tests
        assert isinstance(test.stabilizer, PauliString)

    def test_random_test_generation(self, fx_rng: Generator) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        graph: Graph = circuit.transpile().pattern.to_opengraph().graph

        strategy: VerificationStrategy = RandomTraps()
        sampler = strategy.build_sampler(graph)
        assert isinstance(sampler, RandomTestSampler)

        test = sampler.sample_test(fx_rng)
        assert isinstance(test, Test)
        assert isinstance(test.stabilizer, PauliString)

    @pytest.mark.parametrize("strategy", (FK12(), Dummyless(), RandomTraps()))
    def test_all_strategies_noiseless(self, fx_rng: Generator, strategy: VerificationStrategy) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=20, n_test=20, strategy=strategy)
        runner = Runner(rng=fx_rng)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        client = ClientV2()
        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)
        assert protocol.decide(outcome, threshold=0)

    def test_custom_strategy_noiseless(self, fx_rng: Generator) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = ClientV2()
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=20, n_test=40, strategy=CustomStrategy())
        runner = Runner(rng=fx_rng)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)

        for trap_results in protocol.extract_trap_results(outcome).values():
            assert all(result == TrapResult.Pass for result in trap_results.values())

        for test_result in protocol.extract_test_results(outcome).values():
            assert test_result == TestResult.Pass

    @pytest.mark.parametrize("manual", (False,))
    def test_FK12(self, manual: bool) -> None:
        with Path("tests/test_circuits/table.json").open() as f:
            table = json.load(f)
            circuits = list(table.keys())

        pattern = load_pattern_from_circuit(circuit_label=circuits[0])
        graph = pattern.to_opengraph().graph

        colors: list[set[int]] = []
        # TODO: compute manual coloring for pattern and assign it to colors
        # Then parametrize `manual` as a tuple (True, False)
        fk_strategy = FK12(manual_coloring=colors) if manual else FK12()
        sampler = fk_strategy.build_sampler(graph)

        assert len(sampler.tests) != 0
        assert all(isinstance(test, Test) for test in sampler.tests)

    def test_FK12_manual_fail(self, fx_rng: Generator) -> None:
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        graph = pattern.to_opengraph().graph
        nodes = graph.nodes

        # First coloring should fail as it does not include all nodes in the graph
        strategy1 = FK12(manual_coloring=[{0}, set()])
        # Second coloring should fail as nodes belong to multiple colors
        strategy2 = FK12(manual_coloring=[set(nodes), {next(iter(nodes))}])

        for strat in (strategy1, strategy2):
            with pytest.raises(ValueError):
                _ = strat.build_sampler(graph)

    def test_dummyless(self, fx_rng: Generator) -> None:
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        graph = pattern.to_opengraph().graph

        strategy = Dummyless()
        sampler = strategy.build_sampler(graph)
        stabilizers = [test.stabilizer for test in sampler.tests]
        assert len(stabilizers) != 0, "No tests generated"

        # Each stabilizer must be a tensor product of I, X, Y only (no Z)
        for stab in stabilizers:
            assert stab.pauli_indices("Z") == [], f"Stabilizer contains Z: {stab}"

        # Linear independence over F2: represent each stabilizer as a 2n binary row vector
        # (X-component || Z-component), stack into MatGF2, check rank == |V|-1.
        # stim encodes paulis as: 0=I, 1=X, 2=Y, 3=Z
        n = len(stabilizers[0])
        rows = np.array(
            [
                [int(stab[i] in (1, 2)) for i in range(n)]  # X part
                + [int(stab[i] in (2, 3)) for i in range(n)]  # Z part
                for stab in stabilizers
            ],
            dtype=np.uint8,
        )
        mat = MatGF2(rows)
        rank = mat.rank()

        # Each connected component contributes one degree of freedom (its own "logical qubit"),
        # so the generators must span a space of dimension |V| - n_components.
        n_components = nx.number_connected_components(graph)
        assert rank == len(graph.nodes) - n_components
