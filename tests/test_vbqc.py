from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from graphix.noise_models import DepolarisingNoiseModel, NoiseModel
from graphix.random_objects import rand_circuit
from graphix.states import BasicStates
from graphix_qasm_parser import OpenQASMParser

from tests.test_secrets import ALL_FLAGS
from veriphix.client import ClientV2
from veriphix.delegate import Runner
from veriphix.malicious_noise_model import MaliciousNoiseModel
from veriphix.task import BQPComp
from veriphix.verify import VerificationProtocol
from veriphix.verify.protocol import TestResult, TrapResult
from veriphix.verify.strategy import FK12

if TYPE_CHECKING:
    import numpy as np
    from graphix.measurements import Outcome
    from graphix.pattern import Pattern
    from numpy.random import Generator

    from veriphix.secrets import SecretFlags


def load_pattern_from_circuit(circuit_label: str) -> Pattern:
    parser = OpenQASMParser()
    circuit = parser.parse_file(Path("tests/test_circuits") / circuit_label)
    pattern = circuit.transpile().pattern
    return pattern.minimize_space()


class TestVBQC:
    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_trap_and_test_results(self, fx_rng: np.random.Generator, flags: SecretFlags) -> None:
        nqubits = 3
        depth = 5
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = ClientV2(flags)
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=20, n_test=40)
        runner = Runner(rng=fx_rng)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)

        for _, trap_results in protocol.extract_trap_results(outcome).values():
            assert all(result == TrapResult.Pass for result in trap_results.values())

        for _, test_result in protocol.extract_test_results(outcome).values():
            assert test_result == TestResult.Pass

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_BQP_circuits(self, fx_rng: Generator, flags: SecretFlags) -> None:
        with Path("tests/test_circuits/table.json").open() as f:
            table = json.load(f)
            circuits = [name for name, prob in table.items()]

        client = ClientV2(flags)
        protocol = VerificationProtocol(n_comp=40, n_test=20, strategy=FK12())

        for circuit_label in circuits:
            pattern = load_pattern_from_circuit(circuit_label=circuit_label)
            task = BQPComp(pattern, index=0)
            runner = Runner(rng=fx_rng)
            input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

            outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)
            assert protocol.decide(outcome, threshold=0)
            bqp_result = task.aggregate_computation_results(outcome)
            assert int(bqp_result) == find_correct_value(circuit_label)

    @pytest.mark.parametrize("flags", ALL_FLAGS)
    def test_empty_noise_model(self, fx_rng: Generator, flags: SecretFlags) -> None:
        nqubits = 3
        depth = 3
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = ClientV2(flags)
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=20, n_test=40)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        noise_model = DepolarisingNoiseModel(
            measure_error_prob=0,
            entanglement_error_prob=0,
            x_error_prob=0,
            z_error_prob=0,
            measure_channel_prob=0,
        )
        runner = Runner(noise_model=noise_model, rng=fx_rng)
        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)

        for _, trap_results in protocol.extract_trap_results(outcome).values():
            assert all(result == TrapResult.Pass for result in trap_results.values())

    @pytest.mark.parametrize("noise_model_name", ["depolarising", "malicious"])
    def test_noise_models(self, fx_rng: Generator, noise_model_name: str) -> None:
        nqubits = 3
        depth = 3
        circuit = rand_circuit(nqubits, depth, fx_rng)
        pattern = circuit.transpile().pattern

        client = ClientV2()
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=20, n_test=40)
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

        runner = Runner(noise_model=noise_model, rng=fx_rng)
        outcome = client.run_protocol(task.pattern, input_state, protocol, runner, fx_rng)

        failures = 0
        for _, test_result in protocol.extract_test_results(outcome).values():
            if test_result == TestResult.Fail:
                failures += 1

        # For now this fails, no tests are failing!
        assert failures > 0


def find_correct_value(circuit_name: str) -> Outcome:
    with Path("tests/test_circuits/table.json").open() as f:
        table = json.load(f)
        # return 1 if yes instance
        # return 0 else (no instance, as circuits are already filtered)
        # print(table[circuit_name])
        return round(table[circuit_name])
