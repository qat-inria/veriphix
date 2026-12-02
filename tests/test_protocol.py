from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from veriphix.task import ProtocolOutcome
from veriphix.verify.protocol import TestResult as Result
from veriphix.verify.protocol import VerificationProtocol
from veriphix.verify.strategy import Test as StrategyTest


def generate_test() -> StrategyTest:
    """Test on a path graph ``0-1-2`` with traps ``{0}`` and ``{2}``, of stabilizer ``+XZX``."""
    return StrategyTest(graph=nx.path_graph(3), traps=frozenset({frozenset({0}), frozenset({2})}))


class TestProtocol:
    @pytest.mark.parametrize(
        ("row", "expected"),
        [
            ([False, False, False], Result.Pass),
            ([True, False, False], Result.Fail),
            ([True, False, True], Result.Fail),
        ],
    )
    def test_extract_test_results(self, row: list[bool], expected: Result) -> None:
        """Test that a test round fails if and only if at least one of its traps fails."""
        test = generate_test()
        outcome = ProtocolOutcome(np.array([row]), {0: test}, {0: 0, 1: 1, 2: 2})
        assert VerificationProtocol(n_comp=0, n_test=1).extract_test_results(outcome) == {0: (test, expected)}

    @pytest.mark.parametrize(("threshold", "expected"), [(0.4, False), (0.5, True)])
    def test_decide(self, threshold: float, expected: bool) -> None:
        """Test that the delegation is accepted if the fraction of failed test rounds is at most ``threshold``."""
        test = generate_test()
        table = np.array([[False, False, False], [True, False, True]])
        outcome = ProtocolOutcome(table, {0: test, 1: test}, {0: 0, 1: 1, 2: 2})
        assert VerificationProtocol(n_comp=0, n_test=2).decide(outcome, threshold) is expected
