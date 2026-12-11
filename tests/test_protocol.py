from __future__ import annotations

from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pytest
from graphix import Axis
from numpy.random import PCG64, Generator

from veriphix import BQPComp, Client, TestResult, VerificationProtocol
from veriphix.outcome import ProtocolOutcome
from veriphix.verify import Test

if TYPE_CHECKING:
    from tests.conftest import RandPatternFactory


def generate_test() -> Test:
    """Test on a path graph ``0-1-2`` with traps ``{0}`` and ``{2}``, of stabilizer ``+XZX``."""
    return Test(graph=nx.path_graph(3), traps=frozenset({frozenset({0}), frozenset({2})}), measurement_basis=Axis.X)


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
    def test_decide_no_test_rounds(self, fx_bg: PCG64, jumps: int, fx_rand_pattern_factory: RandPatternFactory) -> None:
        rng = Generator(fx_bg.jumped(jumps))
        pattern = fx_rand_pattern_factory(rng)

        client = Client()
        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=10, n_test=0)

        outcome = client.run_protocol(task, protocol, rng=rng)
        test_results = protocol.extract_test_results(outcome).values()

        assert len(test_results) == 0
        assert outcome.nrows == protocol.n_comp
        with pytest.warns(UserWarning, match="no tests"):
            assert protocol.decide(outcome, 0)

    @pytest.mark.parametrize("jumps", range(1, 5))
    def test_extract_trap_results(self, fx_bg: PCG64, jumps: int, fx_rand_pattern_factory: RandPatternFactory) -> None:
        """Test that each test round has one result per trap of its test."""
        rng = Generator(fx_bg.jumped(jumps))
        pattern = fx_rand_pattern_factory(rng, nqubits=3, depth=5)

        task = BQPComp(pattern, index=0)
        protocol = VerificationProtocol(n_comp=0, n_test=10)
        outcome = Client().run_protocol(task, protocol, rng=rng)
        for round_row, trap_results in protocol.extract_trap_results(outcome).items():
            test = outcome.test_rows[round_row]
            assert test.traps == frozenset(trap_results.keys())
