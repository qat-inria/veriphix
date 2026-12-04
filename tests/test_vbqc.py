from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from graphix import BasicStates, DepolarisingNoiseModel, NoiseModel
from graphix.random_objects import rand_circuit
from graphix_qasm_parser import OpenQASMParser
from numpy.random import Generator

from tests.test_secrets import ALL_FLAGS
from veriphix import FK12, BQPComp, Client, Runner, TestResult, TrapResult, VerificationProtocol
from veriphix.malicious_noise_model import MaliciousNoiseModel

if TYPE_CHECKING:
    import numpy as np
    from graphix import Pattern
    from graphix.measurements import Outcome
    from numpy.random import PCG64

    from tests.conftest import RandPatternFactory
    from veriphix.blind import SecretFlags


def load_pattern_from_circuit(circuit_label: str) -> Pattern:
    parser = OpenQASMParser()
    circuit = parser.parse_file(Path("tests/test_circuits") / circuit_label)
    pattern = circuit.transpile().pattern
    return pattern.minimize_space()


class TestVBQC:
    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_trap_and_test_results(
        self, fx_rng: np.random.Generator, flags: SecretFlags, fx_rand_pattern_factory: RandPatternFactory
    ) -> None:
        pattern = fx_rand_pattern_factory(fx_rng, nqubits=3, depth=5)

        client = Client(flags)
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=20)
        outcome = client.run_protocol(task, protocol, rng=fx_rng)

        for trap_results in protocol.extract_trap_results(outcome).values():
            assert all(result == TrapResult.Pass for result in trap_results.values())

        for test_result in protocol.extract_test_results(outcome).values():
            assert test_result == TestResult.Pass

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_BQP_circuits(self, fx_rng: Generator, flags: SecretFlags) -> None:
        with Path("tests/test_circuits/table.json").open() as f:
            table = json.load(f)
            circuits = [name for name, _ in table.items()]

        client = Client(flags)
        protocol = VerificationProtocol(n_comp=20, n_test=10, strategy=FK12())

        for circuit_label in circuits:
            pattern = load_pattern_from_circuit(circuit_label=circuit_label)
            task = BQPComp(pattern, index=0)
            outcome = client.run_protocol(task, protocol, rng=fx_rng)
            assert protocol.decide(outcome, threshold=0)
            bqp_result = task.aggregate_computation_results(outcome)
            assert int(bqp_result) == find_correct_value(circuit_label)

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_empty_noise_model(self, fx_rng: Generator, flags: SecretFlags) -> None:
        nqubits = 3
        depth = 3
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = Client(flags)
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=20)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        noise_model = DepolarisingNoiseModel(
            measure_error_prob=0,
            entanglement_error_prob=0,
            x_error_prob=0,
            z_error_prob=0,
            measure_channel_prob=0,
        )
        runner = Runner(noise_model=noise_model)
        outcome = client.run_protocol(task, protocol, input_state, runner, fx_rng)

        for trap_results in protocol.extract_trap_results(outcome).values():
            assert all(result == TrapResult.Pass for result in trap_results.values())

    @pytest.mark.parametrize("noise_model_name", ["depolarising", "malicious"])
    def test_noise_models(self, fx_rng: Generator, noise_model_name: str) -> None:
        nqubits = 3
        depth = 3
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = Client()
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=20)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        noise_model: NoiseModel
        if noise_model_name == "depolarising":
            noise_model = DepolarisingNoiseModel(
                measure_error_prob=1,
                entanglement_error_prob=1,
                x_error_prob=1,
                z_error_prob=1,
                measure_channel_prob=1,
            )
        elif noise_model_name == "malicious":
            subset_size = fx_rng.integers(1, len(task.pattern.nodes()))
            malicious_nodes = fx_rng.choice(list(task.pattern.nodes()), size=subset_size, replace=False)

            noise_model = MaliciousNoiseModel(
                nodes=malicious_nodes,
                prob=1,
                rng=fx_rng,
            )
        else:
            raise ValueError(f"Unknown noise model: {noise_model_name}")

        runner = Runner(noise_model=noise_model)
        outcome = client.run_protocol(task, protocol, input_state, runner, fx_rng)

        assert any(test_result == TestResult.Fail for test_result in protocol.extract_test_results(outcome).values())

    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_malicious_attack_per_round(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that the attack of the malicious noise model is drawn independently in each round.

        With ``prob=0.5`` on every node, some test rounds are attacked and fail,
        while the others are noiseless and pass.
        """
        rng = Generator(fx_bg.jumped(jumps))
        pattern = rand_circuit(3, 3, rng).transpile().pattern
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=40)
        noise_model = MaliciousNoiseModel(nodes=task.pattern.nodes(), prob=0.5, rng=rng)

        outcome = Client().run_protocol(task, protocol, runner=Runner(noise_model=noise_model), rng=rng)

        test_results = set(protocol.extract_test_results(outcome).values())
        assert test_results == {TestResult.Pass, TestResult.Fail}


def find_correct_value(circuit_name: str) -> Outcome:
    with Path("tests/test_circuits/table.json").open() as f:
        table = json.load(f)
        # return 1 if yes instance
        # return 0 else (no instance, as circuits are already filtered)
        # print(table[circuit_name])
        return round(table[circuit_name])
