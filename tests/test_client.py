from collections.abc import Callable, Sequence
from typing import TypeVar

import networkx as nx
import numpy as np
import pytest
from graphix import Measurement, OpenGraph, Pattern
from graphix.command import Command
from graphix.measurements import Outcome
from graphix.pauli import Pauli
from graphix.random_objects import rand_circuit
from graphix.sim.base_backend import Backend
from graphix.sim.statevec import Statevector
from graphix.states import BasicStates, PlanarState
from numpy.random import PCG64, Generator
from stim import PauliString
from typing_extensions import override

from veriphix.client import Client
from veriphix.delegate import (
    ComputationMeasurements,
    DelegateMeasureMethod,
    DelegatePrepareMethod,
    Runnable,
    Runner,
    delegate,
)
from veriphix.pattern import DelegablePattern
from veriphix.secrets import SecretFlags
from veriphix.secrets import Secrets as SecretsV2
from veriphix.verify.protocol import ProtocolOutcome
from veriphix.verify.protocol import VerificationProtocol as VerificationProtocolV2

from .test_secrets import ALL_FLAGS

StateT = TypeVar("StateT")


def decode_output(
    node: int, results: dict[int, Outcome], delegable_pattern: DelegablePattern, secrets: SecretsV2
) -> tuple[int, int]:
    """Compute the ``(Z, X)`` byproduct corrections to apply on an output node.

    On top of the flow-induced byproduct (the sum over the ``z_domain`` /
    ``x_domain`` dependencies), the blinding has to be undone:

    - the ``Z`` correction absorbs the ``r`` one-time-pad (applied to every
      node) and the ``a_N`` encryption (the ``X`` Pauli propagated from the
      neighbours' ``a`` secrets through the entangling ``CZ``\\ s);
    - the ``X`` correction absorbs the input node's own ``a`` encryption.
    """
    z_decoding = sum(results[z_dep] for z_dep in delegable_pattern.z_byproducts.get(node, set())) % 2
    z_decoding ^= node in secrets.decoding_r
    x_decoding = sum(results[x_dep] for x_dep in delegable_pattern.x_byproducts.get(node, set())) % 2
    x_decoding ^= node in secrets.a
    return z_decoding, x_decoding


def decode_quantum_output(
    results: dict[int, Outcome],
    delegable_pattern: DelegablePattern,
    secrets: SecretsV2,
    output_nodes: Sequence[int],
    backend: Backend[StateT],
) -> None:
    for node in output_nodes:
        z_decoding, x_decoding = decode_output(node, results, delegable_pattern, secrets)
        if z_decoding:
            backend.correct_byproduct(Command.Z(node, set()))
        if x_decoding:
            backend.correct_byproduct(Command.X(node, set()))


def generate_pattern_rnd_circuit(nqubits: int, depth: int, rng: Generator) -> Pattern:
    circuit = rand_circuit(nqubits, depth, rng)
    return circuit.transpile().pattern


def generate_pattern_og() -> Pattern:
    # Note: outputs are reversed!
    og = OpenGraph(graph=nx.path_graph(3), input_nodes=[], output_nodes=[2, 1], measurements={0: Measurement.X})
    return og.to_pattern()


type PatternGenerator = Callable[[Generator], Pattern]
pattern_generators: list[PatternGenerator] = [
    lambda rng: generate_pattern_rnd_circuit(2, 1, rng),
    lambda rng: generate_pattern_og(),
]


class TestClientV2:
    def test_init_client(self) -> None:
        client = Client()
        assert client.secret_flags == SecretFlags(a=True, r=True, theta=True)

    @pytest.mark.parametrize(
        "flags",
        ALL_FLAGS,
    )
    @pytest.mark.parametrize("pattern_generator", pattern_generators)
    @pytest.mark.parametrize("jumps", range(1, 5))
    def test_quantum_output(
        self, fx_bg: PCG64, flags: SecretFlags, pattern_generator: PatternGenerator, jumps: int
    ) -> None:
        """Test for equal output state when Client blinds the computation with only a secret ('r', 'a' or 'theta')."""
        rng = Generator(fx_bg.jumped(jumps))
        pattern = pattern_generator(rng)
        input_state = [BasicStates.PLUS] * len(pattern.input_nodes)
        state_ref = pattern.simulate(input_state=input_state, rng=rng)

        pattern.standardize()

        runner: Runner[Statevector] = Runner(rng=rng)

        delegable_pattern = DelegablePattern.from_pattern(pattern)
        client = Client(flags)
        states_mapping = client.generate_computation_states(delegable_pattern.public, input_state)
        computation_plan = ComputationMeasurements(delegable_pattern.measurements)
        runnable = client.build_runnable(delegable_pattern, states_mapping, computation_plan, rng)
        run_result = next(delegate(iter([runnable]), runner))

        assert runner._server is not None
        match run_result:
            case dict():
                decode_quantum_output(
                    run_result,
                    delegable_pattern,
                    runnable.measure_method.secrets,
                    pattern.output_nodes,
                    runner._server,
                )
            case _:
                pass

        assert runner._server.state.isclose(state_ref)

    @pytest.mark.parametrize("jumps", range(1, 5))
    def test_r_secret_results(self, fx_bg: PCG64, jumps: int) -> None:
        """Tests that when the Client has a 'r' secret, the measurement outcomes returned by the Server are indeed XORed by 'r' before"""
        # Generate and standardize pattern
        nqubits = 2
        depth = 1
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(nqubits, depth, rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        server_results: dict[int, Outcome] = {}

        class CacheMeasureMethod(DelegateMeasureMethod):
            @override
            def store_measurement_outcome(self, node: int, result: Outcome) -> None:
                nonlocal server_results
                server_results[node] = result
                super().store_measurement_outcome(node, result)

        input_state = [BasicStates.PLUS] * nqubits

        runner: Runner[Statevector] = Runner(rng=rng)

        delegable_pattern = DelegablePattern.from_pattern(pattern)
        states_mapping = Client.generate_computation_states(delegable_pattern.public, input_state)
        computation_plan = ComputationMeasurements(delegable_pattern.measurements)

        secret_flags = SecretFlags(a=False)
        secrets = SecretsV2.sample(delegable_pattern.open_graph, secret_flags, rng=rng)
        measure_method = CacheMeasureMethod(secrets, computation_plan)
        prepare_method = DelegatePrepareMethod(secrets.blind_state_mapping(states_mapping))
        runnable = Runnable(delegable_pattern.public, measure_method, prepare_method)

        run_result = next(delegate(iter([runnable]), runner))

        match run_result:
            case dict():
                for node, outcome in run_result.items():
                    # Compare results on the client side and on the server side : should differ by r[node]
                    client_flip_value = node in secrets.decoding_r
                    server_result = server_results[node]
                    assert outcome == (server_result + client_flip_value) % 2
            case _:
                pass

    @pytest.mark.parametrize("jumps", range(1, 3))
    def test_stream_runs(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that the rounds are drawn in the protocol's proportions, in an order fixed by the seed."""
        pattern = generate_pattern_rnd_circuit(2, 1, Generator(fx_bg.jumped(jumps)))
        delegable_pattern = DelegablePattern.from_pattern(pattern)
        input_state = [BasicStates.PLUS] * len(pattern.input_nodes)
        protocol = VerificationProtocolV2(n_comp=10, n_test=10)  # defaults to FK12

        def test_round_flags() -> list[bool]:
            rng = Generator(fx_bg.jumped(jumps))
            return [
                isinstance(item, tuple) for item in Client().stream_runs(delegable_pattern, input_state, protocol, rng)
            ]

        flags = test_round_flags()
        assert sum(flags) == protocol.n_test
        assert len(flags) == protocol.n_comp + protocol.n_test
        assert flags == test_round_flags()

    def test_generate_test_states(self) -> None:
        """Test that each node is prepared in the +1 eigenstate of its Pauli in the stabilizer."""
        paulis = "XYZ"
        nodes = dict.fromkeys([2, 0, 1]).keys()  # Set whose iteration order differs from the node labels
        states = Client.generate_test_states(nodes, PauliString(paulis))
        for node, pauli in enumerate(paulis):
            psi = Statevector(data=states[node], nqubit=1).psi
            assert np.allclose(getattr(Pauli, pauli).matrix @ psi, psi)

    def test_build_runnable_fresh_secrets(self, fx_rng: Generator) -> None:
        """Test that every run is blinded with newly sampled secrets."""
        pattern = generate_pattern_rnd_circuit(3, 3, fx_rng)
        delegable_pattern = DelegablePattern.from_pattern(pattern)
        states_mapping = Client.generate_computation_states(
            delegable_pattern.public, [BasicStates.PLUS] * len(pattern.input_nodes)
        )
        plan = ComputationMeasurements(delegable_pattern.measurements)
        client = Client()
        runnables = [client.build_runnable(delegable_pattern, states_mapping, plan, fx_rng) for _ in range(2)]
        assert runnables[0].measure_method.secrets != runnables[1].measure_method.secrets

    def test_run_protocol(self, fx_bg: PCG64) -> None:
        """Test the default input state and the layout of the outcome table."""
        pattern = generate_pattern_rnd_circuit(2, 1, Generator(fx_bg))
        protocol = VerificationProtocolV2(n_comp=1, n_test=1)  # defaults to FK12

        def run(input_state: Sequence[PlanarState] | None) -> ProtocolOutcome:
            runner = Runner(rng=Generator(fx_bg.jumped(1)))
            return Client().run_protocol(pattern, input_state, protocol, runner, Generator(fx_bg.jumped(2)))

        outcome = run(None)
        assert np.array_equal(outcome.outcome_table, run([BasicStates.PLUS] * len(pattern.input_nodes)).outcome_table)

        assert outcome.outcome_table.shape == (2, len(pattern.nodes()))
        assert len(outcome.test_rows) == protocol.n_test
        output_cols = [outcome.node_col_mapping[node] for node in pattern.output_nodes]
        assert not outcome.outcome_table[:, output_cols].any()

    def test_run_protocol_invalid_input(self, fx_rng: Generator) -> None:
        """Test that an input state of the wrong size is rejected."""
        pattern = generate_pattern_rnd_circuit(2, 1, fx_rng)
        protocol = VerificationProtocolV2(n_comp=1, n_test=1)  # defaults to FK12
        with pytest.raises(ValueError, match="Number of input states"):
            Client().run_protocol(pattern, [BasicStates.PLUS], protocol, Runner(), fx_rng)
