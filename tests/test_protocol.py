from __future__ import annotations

from graphix import BasicStates
from graphix.random_objects import rand_circuit
import networkx as nx
import numpy as np
from numpy.random import PCG64, Generator
import pytest

from veriphix import Runner
from veriphix.client import ClientV2
from veriphix.task import BQPComp
from veriphix.verify.protocol import ProtocolOutcome, VerificationProtocol
from veriphix.verify.protocol import TestResult
from veriphix.verify.strategy import Test


def generate_test() -> Test:
    """Test on a path graph ``0-1-2`` with traps ``{0}`` and ``{2}``, of stabilizer ``+XZX``."""
    return Test(graph=nx.path_graph(3), traps=frozenset({frozenset({0}), frozenset({2})}))


class TestProtocol:
    @pytest.mark.parametrize(
        ("row", "expected"),
        [
            ([False, False, False], TestResult.Pass),
            ([True, False, False], TestResult.Fail),
            ([True, False, True], TestResult.Fail),
        ],
    )
    def test_extract_test_results(self, row: list[bool], expected: TestResult) -> None:
        """Test that a test round fails if and only if at least one of its traps fails."""
        test = generate_test()
        outcome = ProtocolOutcome(np.array([row]), {0: test}, {0: 0, 1: 1, 2: 2})
        test_results = VerificationProtocol(n_comp=0, n_test=1).extract_test_results(outcome)
        assert outcome.test_rows[0] == test
        assert test_results == {0: expected}

    @pytest.mark.parametrize(("threshold", "expected"), [(0.4, False), (0.5, True)])
    def test_decide(self, threshold: float, expected: bool) -> None:
        """Test that the delegation is accepted if the fraction of failed test rounds is at most ``threshold``."""
        test = generate_test()
        table = np.array([[False, False, False], [True, False, True]])
        outcome = ProtocolOutcome(table, {0: test, 1: test}, {0: 0, 1: 1, 2: 2})
        assert VerificationProtocol(n_comp=0, n_test=2).decide(outcome, threshold) is expected

    @pytest.mark.parametrize("jumps", range(1, 5))
    def test_extract_trap_results(self,  fx_bg: PCG64, jumps: int) -> None:
        nqubits = 3
        depth = 5
        rng = Generator(fx_bg.jumped(jumps))
        circuit = rand_circuit(nqubits, depth, rng)
        pattern = circuit.transpile().pattern

        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=10)
        runner = Runner(rng=rng)
        input_state = [BasicStates.PLUS for _ in pattern.input_nodes]

        outcome = ClientV2().run_protocol(task.pattern, input_state, protocol, runner, rng)
        for round, trap_results in protocol.extract_trap_results(outcome).items():
            test = outcome.test_rows[round]
            assert test.traps == frozenset(trap_results.keys())
