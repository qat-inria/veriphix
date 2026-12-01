from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pytest
from graphix import BasicStates, Pattern
from graphix._linalg import MatGF2
from graphix.random_objects import rand_circuit
from graphix.sim.statevec import StatevectorBackend
from graphix_qasm_parser import OpenQASMParser
from stim import PauliString

from veriphix.blinding import Secrets
from veriphix.client import Client, ClientV2
from veriphix.delegate import Runner
from veriphix.protocol import VerificationProtocol as VerificationProtocolV2
from veriphix.protocols import FK12, Dummyless, RandomTraps, VerificationProtocol
from veriphix.strategies import (
    FK12V2,
    DummylessV2,
    EnumeratedTestSampler,
    RandomTestSampler,
    RandomTrapsV2,
    Test,
    VerificationStrategy,
)
from veriphix.tasks import BQPComp

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.strategies import Graph


class TestProtocols:
    @pytest.mark.parametrize("protocol_class", (FK12, RandomTraps))
    def test_noiseless_all_protocols(
        self, fx_rng: np.random.Generator, protocol_class: type[VerificationProtocol]
    ) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        protocol = protocol_class()
        client = Client(pattern=pattern, protocol=protocol, rng=fx_rng)
        canvas = client.sample_canvas(rng=fx_rng)
        run_results = client.delegate_canvas(canvas=canvas, backend_cls=StatevectorBackend, rng=fx_rng)
        decision, _, result_analysis = client.analyze_outcomes(canvas=canvas, outcomes=run_results)
        assert decision
        assert result_analysis.nr_failed_test_rounds == 0

    @pytest.mark.parametrize("manual", (True, False))
    def test_FK(self, fx_rng: np.random.Generator, manual: bool) -> None:
        """
        Tests that for a given circuit, we can indeed generate test runs from the graph coloring approach of FK
        """
        parser = OpenQASMParser()

        def load_pattern_from_circuit(circuit_label: str) -> Pattern:
            circuit = parser.parse_file(Path("tests/test_circuits") / circuit_label)
            pattern = circuit.transpile().pattern
            pattern.minimize_space()
            return pattern

        with Path("tests/test_circuits/table.json").open() as f:
            table = json.load(f)
            circuits = list(table.keys())
        pattern = load_pattern_from_circuit(circuit_label=circuits[0])
        # colors = veriphix.sampling_circuits.brickwork_state_transpiler.get_bipartite_coloring(pattern=pattern)

        # fk_protocol = FK12(manual_colouring=colors) if manual else FK12()
        fk_protocol = FK12()
        client = Client(pattern=pattern, protocol=fk_protocol, rng=fx_rng)
        assert fk_protocol.create_test_runs(client=client) != []

    def test_create_test_run_manual_fail(self, fx_rng: Generator) -> None:
        """testing not all qubits in the manual colouring"""

        # generate random circuit
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        # transpile to pattern
        pattern = circuit.transpile().pattern
        pattern.standardize()

        # initialise client
        protocol = FK12(manual_colouring=({0}, set()))
        client = Client(pattern=pattern, protocol=protocol, autogen=False, rng=fx_rng)
        client.preprocess_pattern()
        client.create_blind_patterns(rng=fx_rng)
        with pytest.raises(ValueError):  # trivially duplicate a node
            protocol.create_test_runs(client=client)

    def test_create_test_run_manual_fail_improper(self, fx_rng: Generator) -> None:
        """testing manual colouring not proper"""

        # generate random circuit
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        # transpile to pattern
        pattern = circuit.transpile().pattern
        pattern.standardize()

        nodes = pattern.nodes()

        # initialise client
        protocol = FK12(manual_colouring=(set(nodes), {next(iter(nodes))}))
        client = Client(pattern=pattern, autogen=False, rng=fx_rng)
        client.preprocess_pattern()
        client.create_blind_patterns(rng=fx_rng)
        with pytest.raises(ValueError):  # trivially duplicate a node
            protocol.create_test_runs(client=client)

    def test_random_traps(self, fx_rng: np.random.Generator) -> None:
        """
        Nothing is done more than in 'test_noiseless_all_protocols'
        """
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        secrets = Secrets(r=True, a=True, theta=True)
        protocol = RandomTraps()
        client = Client(pattern=pattern, secrets=secrets, protocol=protocol, rng=fx_rng)
        canvas = client.sample_canvas(rng=fx_rng)
        run_results = client.delegate_canvas(canvas=canvas, backend_cls=StatevectorBackend, rng=fx_rng)
        decision, _, result_analysis = client.analyze_outcomes(canvas=canvas, outcomes=run_results)
        assert decision
        assert result_analysis.nr_failed_test_rounds == 0

    def test_dummyless(self, fx_rng: np.random.Generator) -> None:
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        secrets = Secrets(r=True, a=True, theta=True)
        protocol = Dummyless()
        client = Client(pattern=pattern, secrets=secrets, protocol=protocol, rng=fx_rng)

        stabilizers = [run.stabilizer for run in protocol.create_test_runs(client=client)]
        assert stabilizers, "no test runs generated"

        # Each stabilizer must be a tensor product of I, X, Y only (no Z)
        for stab in stabilizers:
            assert stab.pauli_indices("Z") == [], f"stabilizer contains Z: {stab}"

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
        n_components = nx.number_connected_components(client.graph)
        assert rank == len(client.graph.nodes) - n_components


class TestStrategies:
    @pytest.mark.parametrize("strategy_cls", (FK12V2, DummylessV2))
    def test_enumerated_test_workflow(self, fx_rng: Generator, strategy_cls: type[VerificationStrategy]) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        graph: Graph = circuit.transpile().pattern.to_opengraph().graph

        strategy: VerificationStrategy = strategy_cls(graph)
        sampler = strategy.build_sampler()
        assert isinstance(sampler, EnumeratedTestSampler)
        assert all(isinstance(test, Test) for test in sampler.tests)

        test = sampler.sample_test(fx_rng)
        assert test in sampler.tests
        assert isinstance(test.stabilizer, PauliString)

    def test_random_test_workflow(self, fx_rng: Generator) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        graph: Graph = circuit.transpile().pattern.to_opengraph().graph

        strategy: VerificationStrategy = RandomTrapsV2(graph)
        sampler = strategy.build_sampler()
        assert isinstance(sampler, RandomTestSampler)

        test = sampler.sample_test(fx_rng)
        assert isinstance(test, Test)
        assert isinstance(test.stabilizer, PauliString)

    @pytest.mark.parametrize("strategy_cls", (FK12V2, DummylessV2, RandomTrapsV2))
    def test_all_strategies_noiseless(
        self, fx_rng: np.random.Generator, strategy_cls: type[VerificationStrategy]
    ) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        task = BQPComp(pattern, index=0)
        graph = task.pattern.to_opengraph().graph
        strategy = strategy_cls(graph)
        protocol = VerificationProtocolV2(n_comp=20, n_test=20, strategy=strategy)
        runner = Runner(server_factory=StatevectorBackend, noise_model=None, rng=fx_rng)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        client = ClientV2()
        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)
        assert task.decide(outcome, threshold=0)
