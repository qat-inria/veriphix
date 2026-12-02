from __future__ import annotations

import enum
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

import numpy as np
from graphix.rng import ensure_rng

from veriphix.verify.strategy import FK12, Test, Trap

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.task import ProtocolOutcome, Row
    from veriphix.verify.strategy import VerificationStrategy


type TestOr[_R] = _R | tuple[_R, Test]


class TestResult(IntEnum):
    Pass = 0
    Fail = 1

    @staticmethod
    def from_bool(outcome: bool) -> TestResult:
        return TestResult.Fail if outcome else TestResult.Pass


TrapResult = TestResult


class Round(Enum):
    """Type of round in a verification protocol.

    Each round is either a computation round or a test round.
    """

    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class VerificationProtocol:
    """A verification protocol.

    Specifies the number of computation and test rounds to be
    executed and holds verification strategy to be used.

    Attributes
    ----------
    n_comp : int
        Number of computation rounds.
    n_test : int
        Number of test rounds.
    strategy : VerificationStrategy, default = FK12
        Strategy used to generate tests.
    """

    n_comp: int
    n_test: int
    strategy: VerificationStrategy = field(default_factory=FK12)

    def shuffle_rounds(self, rng: Generator | None, *, stacklevel: int = 1) -> list[Round]:
        """Return the computation and test rounds in random order.

        Parameters
        ----------
        rng : Generator | None
            Random number generator used to shuffle the rounds. If
            ``None``, a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        list[Round]
            A list of ``n_comp`` computation rounds and ``n_test`` test
            rounds, in random order.
        """
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        rounds = [Round.Computation] * self.n_comp + [Round.Test] * self.n_test
        rng.shuffle(rounds)
        return rounds

    def decide(self, delegation_outcome: ProtocolOutcome, threshold: float) -> bool:
        """Return Yes if # failed rounds <= threshold, else No."""
        test_results = self.extract_test_results(delegation_outcome)
        return bool(np.mean([val for _, val in test_results.values()]) <= threshold)

    def extract_trap_results(
        self, delegation_outcome: ProtocolOutcome
    ) -> dict[Row, tuple[Test, dict[Trap, TrapResult]]]:
        results: dict[Row, tuple[Test, dict[Trap, TrapResult]]] = {}

        for row, test in delegation_outcome.test_rows.items():
            trap_result: dict[Trap, TrapResult] = {}
            for trap in test.traps:
                trap_idx = [delegation_outcome.node_col_mapping[node] for node in trap]
                outcomes = delegation_outcome.outcome_table[row, trap_idx]
                trap_outcome = np.sum(outcomes) % 2 ^ (test.stabilizer.sign == -1)
                trap_result[trap] = TrapResult(int(trap_outcome))
            results[row] = test, trap_result

        return results

    def extract_test_results(self, delegation_outcome: ProtocolOutcome) -> dict[Row, tuple[Test, TestResult]]:
        results: dict[Row, tuple[Test, TestResult]] = {}

        trap_results = self.extract_trap_results(delegation_outcome)
        for row, (test, trap_result) in trap_results.items():
            results[row] = test, TestResult(all(trap_result.values()))

        return results
