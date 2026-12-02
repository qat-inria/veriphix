import unittest
from collections.abc import Callable, Sequence
from typing import TypeVar

import networkx as nx
import numpy as np
import pytest
from graphix import Measurement, OpenGraph, Pattern
from graphix.command import Command, CommandKind
from graphix.measurements import Outcome
from graphix.pauli import Pauli
from graphix.random_objects import rand_circuit
from graphix.sim.base_backend import Backend
from graphix.sim.statevec import Statevector, StatevectorBackend
from graphix.states import BasicStates, PlanarState
from numpy.random import PCG64, Generator
from stim import PauliString
from typing_extensions import override
from veriphix.verify.protocol import VerificationProtocol as VerificationProtocolV2
from veriphix.verify.strategy import FK12
from veriphix.task import ProtocolOutcome

from veriphix.blinding import Secrets
from veriphix.client import CleanPattern, Client, ClientMeasureMethod, ClientV2, PrivateData
from veriphix.delegate import (
    ComputationMeasurements,
    DelegateMeasureMethod,
    DelegatePrepareMethod,
    Runnable,
    Runner,
    delegate,
)
from veriphix.secrets import SecretFlags
from veriphix.secrets import Secrets as SecretsV2
from veriphix.verifying import ComputationRun

from .test_secrets import ALL_FLAGS

StateT = TypeVar("StateT")

def test_clean_pattern(fx_rng: Generator) -> None:
    """
    Test to check that the CleanPattern class accurately removes the measurement angles and by-products from a pattern.
    """
    nqubits = 2
    depth = 1
    circuit = rand_circuit(nqubits, depth, fx_rng)
    pattern = circuit.transpile().pattern
    clean_pattern = CleanPattern.from_pattern(pattern)

    # Check public pattern has no information on measurement angles and no corrections
    for cmd in clean_pattern.public:
        match cmd.kind:
            case CommandKind.M:
                with pytest.raises(AttributeError):
                    _ = cmd.measurement
            case CommandKind.X | CommandKind.Z:
                raise AssertionError("Public pattern contains by-product commands.")
            case _:
                continue

    # Check measurement and by-product data were stored correctly as private data
    assert clean_pattern.private.measurements == pattern.measurement_commands()
    pattern.standardize()
    for cmd in pattern.correction_commands():
        if cmd.kind == CommandKind.X:
            assert clean_pattern.private.x_byproducts[cmd.node] == cmd.domain
        else:
            assert clean_pattern.private.z_byproducts[cmd.node] == cmd.domain


def decode_output(
    node: int, results: dict[int, Outcome], private_data: PrivateData, secrets: SecretsV2
) -> tuple[int, int]:
    """Compute the ``(Z, X)`` byproduct corrections to apply on an output node.

    On top of the flow-induced byproduct (the sum over the ``z_domain`` /
    ``x_domain`` dependencies), the blinding has to be undone:

    - the ``Z`` correction absorbs the ``r`` one-time-pad (applied to every
      node) and the ``a_N`` encryption (the ``X`` Pauli propagated from the
      neighbours' ``a`` secrets through the entangling ``CZ``\\ s);
    - the ``X`` correction absorbs the input node's own ``a`` encryption.
    """
    z_decoding = sum(results[z_dep] for z_dep in private_data.z_byproducts.get(node, set())) % 2
    z_decoding ^= node in secrets.decoding_r
    x_decoding = sum(results[x_dep] for x_dep in private_data.x_byproducts.get(node, set())) % 2
    x_decoding ^= node in secrets.a
    return z_decoding, x_decoding


def decode_quantum_output(
    results: dict[int, Outcome],
    private_data: PrivateData,
    secrets: SecretsV2,
    output_nodes: Sequence[int],
    backend: Backend[StateT],
) -> None:
    for node in output_nodes:
        z_decoding, x_decoding = decode_output(node, results, private_data, secrets)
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
        client = ClientV2()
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

        server_factory = lambda: StatevectorBackend.with_capacity(max_qubits=pattern.max_space())
        runner = Runner(server_factory, rng=rng)

        clean_pattern = CleanPattern.from_pattern(pattern)
        client = ClientV2(flags)
        states_mapping = client.generate_computation_states(clean_pattern.public, input_state)
        computation_plan = ComputationMeasurements(clean_pattern.private.measurements)
        runnable = client.build_runnable(clean_pattern, states_mapping, computation_plan, rng)
        run_result = next(delegate(iter([runnable]), runner))

        assert runner._server is not None
        match run_result:
            case dict():
                decode_quantum_output(
                    run_result,
                    clean_pattern.private,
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

        server_factory = lambda: StatevectorBackend.with_capacity(max_qubits=pattern.max_space())
        runner = Runner(server_factory, rng=rng)

        clean_pattern = CleanPattern.from_pattern(pattern)
        states_mapping = ClientV2.generate_computation_states(clean_pattern.public, input_state)
        computation_plan = ComputationMeasurements(clean_pattern.private.measurements)

        secret_flags = SecretFlags(a=False)
        secrets = SecretsV2.sample(clean_pattern.private.open_graph, secret_flags, rng=rng)
        measure_method = CacheMeasureMethod(secrets, computation_plan)
        prepare_method = DelegatePrepareMethod(secrets.blind_state_mapping(states_mapping))
        runnable = Runnable(clean_pattern.public, measure_method, prepare_method)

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
        clean_pattern = CleanPattern.from_pattern(pattern)
        input_state = [BasicStates.PLUS] * len(pattern.input_nodes)
        protocol = VerificationProtocolV2(n_comp=10, n_test=10, strategy=FK12V2())

        def test_round_flags() -> list[bool]:
            rng = Generator(fx_bg.jumped(jumps))
            return [
                isinstance(item, tuple) for item in ClientV2().stream_runs(clean_pattern, input_state, protocol, rng)
            ]

        flags = test_round_flags()
        assert sum(flags) == protocol.n_test
        assert len(flags) == protocol.n_comp + protocol.n_test
        assert flags == test_round_flags()

    @pytest.mark.xfail(strict=True, reason="States are assigned in the iteration order of `nodes`, not by node label.")
    def test_generate_test_states(self) -> None:
        """Test that each node is prepared in the +1 eigenstate of its Pauli in the stabilizer."""
        paulis = "XYZ"
        nodes = dict.fromkeys([2, 0, 1]).keys()  # Set whose iteration order differs from the node labels
        states = ClientV2.generate_test_states(nodes, PauliString(paulis))
        for node, pauli in enumerate(paulis):
            psi = Statevector(data=states[node], nqubit=1).psi
            assert np.allclose(getattr(Pauli, pauli).matrix @ psi, psi)

    def test_build_runnable_fresh_secrets(self, fx_rng: Generator) -> None:
        """Test that every run is blinded with newly sampled secrets."""
        pattern = generate_pattern_rnd_circuit(3, 3, fx_rng)
        clean_pattern = CleanPattern.from_pattern(pattern)
        states_mapping = ClientV2.generate_computation_states(
            clean_pattern.public, [BasicStates.PLUS] * len(pattern.input_nodes)
        )
        plan = ComputationMeasurements(clean_pattern.private.measurements)
        client = ClientV2()
        runnables = [client.build_runnable(clean_pattern, states_mapping, plan, fx_rng) for _ in range(2)]
        assert runnables[0].measure_method.secrets != runnables[1].measure_method.secrets

    def test_run_protocol(self, fx_bg: PCG64) -> None:
        """Test the default input state and the layout of the outcome table."""
        pattern = generate_pattern_rnd_circuit(2, 1, Generator(fx_bg))
        protocol = VerificationProtocolV2(n_comp=1, n_test=1, strategy=FK12V2())

        def run(input_state: Sequence[PlanarState] | None) -> ProtocolOutcome:
            runner = Runner(StatevectorBackend, rng=Generator(fx_bg.jumped(1)))
            return ClientV2().run_protocol(pattern, input_state, protocol, runner, Generator(fx_bg.jumped(2)))

        outcome = run(None)
        assert np.array_equal(outcome.outcome_table, run([BasicStates.PLUS] * len(pattern.input_nodes)).outcome_table)

        assert outcome.outcome_table.shape == (2, len(pattern.nodes()))
        assert len(outcome.test_rows) == protocol.n_test
        output_cols = [outcome.node_col_mapping[node] for node in pattern.output_nodes]
        assert not outcome.outcome_table[:, output_cols].any()

    def test_run_protocol_invalid_input(self, fx_rng: Generator) -> None:
        """Test that an input state of the wrong size is rejected."""
        pattern = generate_pattern_rnd_circuit(2, 1, fx_rng)
        protocol = VerificationProtocolV2(n_comp=1, n_test=1, strategy=FK12V2())
        with pytest.raises(ValueError, match="Number of input states"):
            ClientV2().run_protocol(pattern, [BasicStates.PLUS], protocol, Runner(StatevectorBackend), fx_rng)


class TestClient:
    def test_standardize(self, fx_rng: Generator) -> None:
        """
        Test to check that the Client-Server delegation works with standardized patterns
        """
        nqubits = 2
        depth = 2
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()

        states = [BasicStates.PLUS for _ in pattern.input_nodes]

        secrets = Secrets(a=True, r=True, theta=True)

        client = Client(pattern=pattern, input_state=states, secrets=secrets, classical_output=True, rng=fx_rng)
        ComputationRun(client).delegate(backend=StatevectorBackend(), rng=fx_rng)
        # No assertion needed

    def test_minimize_space(self, fx_rng: Generator) -> None:
        """
        Test to check that the Client-Server delegation works with patterns re-organized with minimize-space
        """
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        pattern.minimize_space()

        states = [BasicStates.PLUS for _ in pattern.input_nodes]

        secrets = Secrets(a=True, r=True, theta=True)

        client = Client(pattern=pattern, input_state=states, secrets=secrets, classical_output=True, rng=fx_rng)
        ComputationRun(client).delegate(backend=StatevectorBackend(), rng=fx_rng)
        # No assertion needed

    def test_client_input(self, fx_rng: Generator) -> None:
        """test that the Client can input a custom quantum state."""
        # Generate random pattern
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()

        secrets = Secrets(theta=True)

        # Create a |+> state for each input node
        states = [BasicStates.PLUS for node in pattern.input_nodes]

        # Create the client with the input state
        _client = Client(pattern=pattern, input_state=states, secrets=secrets, rng=fx_rng)

        # Assert something...
        # Todo ?

    def test_r_secret_simulation(self, fx_rng: Generator) -> None:
        """Test for equal output state when Client blinds the computation with only a 'r' secret"""
        # Generate and standardize pattern
        nqubits = 2
        depth = 1
        for _i in range(10):
            circuit = rand_circuit(nqubits, depth, fx_rng)
            pattern = circuit.transpile().pattern
            pattern.standardize()

            state = circuit.simulate().state

            backend = StatevectorBackend()
            # Initialize the client
            secrets = Secrets(r=True, a=False, theta=False)
            # Giving it empty will create a random secret
            client = Client(pattern=pattern, secrets=secrets, classical_output=False, rng=fx_rng)
            ComputationRun(client).delegate(backend, rng=fx_rng)
            state_mbqc = backend.state
            np.testing.assert_almost_equal(np.abs(np.dot(state_mbqc.psi.flatten().conjugate(), state.psi.flatten())), 1)

    def test_theta_secret_simulation(self, fx_rng: Generator) -> None:
        """Test for equal output state when Client blinds the computation with only a 'theta' secret"""
        # Generate random pattern
        nqubits = 2
        depth = 1
        for _i in range(10):
            circuit = rand_circuit(nqubits, depth, fx_rng)
            pattern = circuit.transpile().pattern
            pattern.standardize()

            secrets = Secrets(theta=True, a=False, r=False)

            # Create a |+> state for each input node
            states = [BasicStates.PLUS for node in pattern.input_nodes]

            # Create the client with the input state
            client = Client(pattern=pattern, input_state=states, secrets=secrets, classical_output=False, rng=fx_rng)
            backend = StatevectorBackend()
            # Blinded simulation, between the client and the server
            ComputationRun(client).delegate(backend, rng=fx_rng)
            blinded_simulation = backend.state

            # Clear simulation = no secret, just simulate the circuit defined above
            clear_simulation = circuit.simulate().state

            np.testing.assert_almost_equal(
                np.abs(np.dot(blinded_simulation.psi.flatten().conjugate(), clear_simulation.psi.flatten())), 1
            )

    def test_a_secret_simulation(self, fx_rng: Generator) -> None:
        """Test for equal output state when Client blinds the computation with only a 'a' secret"""
        # Generate random pattern
        nqubits = 2
        depth = 1
        for _ in range(10):
            circuit = rand_circuit(nqubits, depth, fx_rng)
            pattern = circuit.transpile().pattern
            pattern.standardize()

            secrets = Secrets(a=True, r=False, theta=False)

            # Create a |+> state for each input node
            states = [BasicStates.PLUS for __ in pattern.input_nodes]

            # Create the client with the input state
            client = Client(pattern=pattern, input_state=states, secrets=secrets, classical_output=False, rng=fx_rng)
            backend = StatevectorBackend()
            # Blinded simulation, between the client and the server
            ComputationRun(client).delegate(backend, rng=fx_rng)
            blinded_simulation = backend.state

            # Clear simulation = no secret, just simulate the circuit defined above
            clear_simulation = circuit.simulate().state
            np.testing.assert_almost_equal(
                np.abs(np.dot(blinded_simulation.psi.flatten().conjugate(), clear_simulation.psi.flatten())), 1
            )

    def test_r_secret_results(self, fx_rng: Generator) -> None:
        """Tests that when the Client has a 'r' secret, the measurement outcomes returned by the Server are indeed XORed by 'r' before"""
        # Generate and standardize pattern
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        server_results = {}

        class CacheMeasureMethod(ClientMeasureMethod):
            @override
            def store_measurement_outcome(self, node: int, result: Outcome) -> None:
                nonlocal server_results
                server_results[node] = result
                super().store_measurement_outcome(node, result)

        # Initialize the client
        secrets = Secrets(r=True, a=False)
        # Giving it empty will create a random secret
        client = Client(pattern=pattern, measure_method_cls=CacheMeasureMethod, secrets=secrets, rng=fx_rng)
        backend = StatevectorBackend()
        ComputationRun(client).delegate(backend, rng=fx_rng)

        for measured_node in client.measurement_db:
            # Compare results on the client side and on the server side : should differ by r[node]
            result = client.results[measured_node]
            client_flip_value = client.secret_datas.r[measured_node] ^ client.secret_datas.a.a_N.get(measured_node, 0)
            server_result = server_results[measured_node]
            assert result == (server_result + client_flip_value) % 2

    def test_qubits_preparation(self, fx_rng: Generator) -> None:
        nqubits = 2
        depth = 1
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        pattern.standardize()
        secrets = Secrets(a=True, r=True, theta=True)

        # Create a |+> state for each input node, and associate index
        states = [BasicStates.PLUS for node in pattern.input_nodes]

        # Create the client with the input state
        client = Client(pattern=pattern, input_state=states, secrets=secrets, rng=fx_rng)

        backend = StatevectorBackend()
        # Blinded simulation, between the client and the server
        client.prepare_states(backend, states_dict=client.computation_states)
        assert set(backend.node_index) == set(pattern.input_nodes)

    def test_UBQC(self, fx_rng: Generator) -> None:
        # Generate random pattern
        nqubits = 2
        # TODO : work on optimization of the quantum communication
        depth = 15
        for _ in range(10):
            circuit = rand_circuit(nqubits, depth, fx_rng)
            pattern = circuit.transpile().pattern
            # pattern.minimize_space()
            # pattern.standardize(method="global")

            secrets = Secrets(a=True, r=True, theta=True)

            # Create a |+> state for each input node, and associate index
            states = [BasicStates.PLUS for _ in pattern.input_nodes]

            # Create the client with the input state
            client = Client(pattern=pattern, input_state=states, secrets=secrets, classical_output=False, rng=fx_rng)

            backend = StatevectorBackend()
            # Blinded simulation, between the client and the server
            # ComputationRun(client).delegate(backend)
            computation = ComputationRun(client=client)
            computation.delegate(backend=backend, rng=fx_rng)
            blinded_simulation = backend.state

            # Clear simulation = no secret, just simulate the circuit defined above
            clear_simulation = circuit.simulate().state
            np.testing.assert_almost_equal(
                np.abs(np.dot(blinded_simulation.psi.flatten().conjugate(), clear_simulation.psi.flatten())), 1
            )

    def test_delegate_pattern(self, fx_rng: Generator) -> None:
        nqubits = 5
        depth = 10
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = Client(pattern=pattern, rng=fx_rng)

        comp_run = ComputationRun(client=client)
        backend = StatevectorBackend()
        outcomes = comp_run.delegate(backend=backend, rng=fx_rng)
        assert outcomes is not None
        # TODO: assert something ? generate BQP computation for that

    def test_graph_clifford_structure(self, fx_rng: Generator) -> None:
        nqubits = 5
        depth = 10
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern
        client = Client(pattern=pattern, rng=fx_rng)
        node_upper_bound = max(client.graph.nodes) + 1
        for node in client.graph.nodes:
            x_string = PauliString(node_upper_bound)
            x_string[node] = "X"
            conjugated_string = client.clifford_structure.inverse()(x_string)
            expected_conjugated_string = PauliString(node_upper_bound)
            expected_conjugated_string[node] = "X"
            for i in client.graph.neighbors(node):
                expected_conjugated_string[i] = "Z"
            assert conjugated_string == expected_conjugated_string

    def test_reorder_output_nodes(self, fx_rng: Generator) -> None:
        # Verify that the delegate simulation respects the
        # non-standard ordering of output nodes (i.e., [2, 1] instead
        # of the usual [1, 2]).
        og = OpenGraph(graph=nx.path_graph(3), input_nodes=[], output_nodes=[2, 1], measurements={0: Measurement.X})
        pattern = og.to_pattern()
        state_ref = pattern.simulate(rng=fx_rng)
        backend = StatevectorBackend()
        secrets = Secrets()
        client = Client(pattern=pattern, secrets=secrets, classical_output=False, rng=fx_rng)
        ComputationRun(client).delegate(backend, rng=fx_rng)
        state_veriphix = backend.state
        assert state_veriphix.isclose(state_ref)

    def test_refresh_computation_states(self, fx_rng: Generator) -> None:
        # Verify that the "computation states" are regenerated when
        # `refresh_randomness` is called.
        # In particular, if the initial secret and the refreshed one
        # do not flip the input state in the same way, the computation
        # states must be updated after the secret refresh.
        og = OpenGraph(
            graph=nx.Graph([(0, 1)]), input_nodes=[0], output_nodes=[1], measurements={0: Measurement.XY(0.75)}
        )
        pattern = og.to_pattern()
        state_ref = pattern.simulate(rng=fx_rng)
        backend = StatevectorBackend()
        secrets = Secrets(a=True)
        fixed_rng = np.random.default_rng(3)
        client = Client(pattern=pattern, secrets=secrets, classical_output=False, rng=fixed_rng)
        old_a = client.secret_datas.a.a.get(0, 0)
        ComputationRun(client).delegate(backend, rng=fixed_rng)
        new_a = client.secret_datas.a.a.get(0, 0)
        # fixed_rng is chosen to satisfy the following assertion.
        assert old_a != new_a
        state_veriphix = backend.state
        assert state_veriphix.isclose(state_ref)

    def test_reject_yz_measurement(self, fx_rng: Generator) -> None:
        og = OpenGraph(
            graph=nx.Graph([(0, 1)]), input_nodes=[], output_nodes=[1], measurements={0: Measurement.YZ(0.1)}
        )
        pattern = og.to_pattern()
        state_ref = pattern.simulate(rng=fx_rng)
        backend = StatevectorBackend()
        secrets = Secrets()
        with pytest.raises(ValueError, match="UBQC only works for measurements in plane XY"):
            client = Client(pattern=pattern, secrets=secrets, classical_output=False, rng=fx_rng)
            ComputationRun(client).delegate(backend, rng=fx_rng)
            state_veriphix = backend.state
            assert state_veriphix.isclose(state_ref)


if __name__ == "__main__":
    unittest.main()
