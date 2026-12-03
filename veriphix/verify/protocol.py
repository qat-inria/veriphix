from __future__ import annotations

import enum
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

import numpy as np
from graphix.rng import ensure_rng

from veriphix.verify.strategy import FK12

if TYPE_CHECKING:
    import numpy.typing as npt
    from numpy.random import Generator

    from veriphix.pattern import Node
    from veriphix.verify.strategy import Test, Trap, VerificationStrategy

    type TestOr[_R] = _R | tuple[_R, Test]
    type Row = int
    type Col = int


class TestResult(IntEnum):
    """Result of a test round or of a single trap."""

    Pass = 0
    Fail = 1

    @staticmethod
    def from_bool(outcome: bool) -> TestResult:
        """Return ``Fail`` if ``outcome`` is ``True``, else ``Pass``."""
        return TestResult.Fail if outcome else TestResult.Pass


# Tell pytest that TestResult is not a test suite
TestResult.__test__ = False     # type: ignore [attr-defined]
TrapResult = TestResult


class Round(Enum):
    """Type of round in a verification protocol.

    Each round is either a computation round or a test round.
    """

    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class ProtocolOutcome:
    """Decoded outcomes of all rounds of a protocol.

    Attributes
    ----------
    outcome_table : npt.NDArray[np.bool]
        Outcomes with one row per round and one column per node.
    test_rows : dict[Row, Test]
        The test of each test round, indexed by row.
    node_col_mapping : dict[Node, Col]
        The column of each node in ``outcome_table``.
    """

    outcome_table: npt.NDArray[np.bool]
    test_rows: dict[Row, Test]
    node_col_mapping: dict[Node, Col]

    @property
    def nrows(self) -> int:
        """Number of rounds."""
        return len(self.outcome_table)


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
        """Accept the delegation if the fraction of failed test rounds is at most ``threshold``.

        Parameters
        ----------
        delegation_outcome : ProtocolOutcome
            The outcomes of the protocol.
        threshold : float
            The maximal fraction of failed test rounds.

        Returns
        -------
        bool
            ``True`` if the delegation is accepted.
        """
        test_results = self.extract_test_results(delegation_outcome)
        return bool(np.mean(list(test_results.values())) <= threshold)

    def extract_trap_results(
        self, delegation_outcome: ProtocolOutcome
    ) -> dict[Row, dict[Trap, TrapResult]]:
        """Return the result of each trap of each test round.

        A trap fails if the parity of the outcomes of its nodes differs from
        the one expected from the sign of the test stabilizer.

        Parameters
        ----------
        delegation_outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        dict[Row, dict[Trap, TrapResult]]
            The result of each trap of each test row. The test of a row is
            available from ``delegation_outcome.test_rows``.
        """
        results: dict[Row, dict[Trap, TrapResult]] = {}

        for row, test in delegation_outcome.test_rows.items():
            trap_result: dict[Trap, TrapResult] = {}
            for trap in test.traps:
                trap_idx = [delegation_outcome.node_col_mapping[node] for node in trap]
                outcomes = delegation_outcome.outcome_table[row, trap_idx]
                trap_outcome = np.sum(outcomes) % 2 ^ (test.stabilizer.sign == -1)
                trap_result[trap] = TrapResult(int(trap_outcome))
            results[row] = trap_result

        return results

    def extract_test_results(self, delegation_outcome: ProtocolOutcome) -> dict[Row, TestResult]:
        """Return the result of each test round.

        Parameters
        ----------
        delegation_outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        dict[Row, TestResult]
            The result of each test row. The test of a row is available
            from ``delegation_outcome.test_rows``.
        """
        results: dict[Row, TestResult] = {}

        trap_results = self.extract_trap_results(delegation_outcome)
        for row, trap_result in trap_results.items():
            results[row] = TestResult(any(trap_result.values()))  # fails if any trap fails

        return results
