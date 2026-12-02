"""
This files contains the abstract classes for defining computational tasks as well as the instances handled by veriphix.
The currently handled tasks are BQP (rVBQC) and Observable Estimation (without PEC mitigation).

"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import assert_never, override

import numpy as np
import numpy.typing as npt
from graphix import Command, Pattern, PauliMeasurement

from veriphix.verify.strategy import Test, Trap

type Node = int

from stim import PauliString

type Observable = PauliString  # placeholder
type Row = int
type Col = int

class TestResult(IntEnum):
    Pass = 0
    Fail = 1

    @staticmethod
    def from_bool(outcome: bool) -> TestResult:
        return TestResult.Fail if outcome else TestResult.Pass

TrapResult = TestResult


@dataclass(frozen=True)
class ProtocolOutcome:
    outcome_table: npt.NDArray[np.bool]
    test_rows: dict[Row, Test]
    node_col_mapping: dict[Node, Col]

    @property
    def nrows(self) -> int:
        return len(self.outcome_table)


class Task[_T: np.generic, _R: np.generic](ABC):  # noqa: UP049
    """Abstract base class for tasks.
    Only concerns computation rounds.

     Parameters
    ----------
    _T : type
        Type of the output returned by the processing of the measurement outcomes of a single round.
    _R : type
        Type of the result produced by the combination of the results of all computaiton rounds.
    """

    pattern: Pattern  # pattern without outputs
    output_nodes: list[int]

    @abstractmethod
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[_T]:
        """Analyze each computation round"""
        ...

    @abstractmethod
    def aggregate(self, comp_results: npt.NDArray[_T]) -> _R:
        """Aggregate results of all computation rounds"""
        ...

    def decide(self, delegation_outcome: ProtocolOutcome, threshold: float) -> bool:
        """Return Yes if # failed rounds <= threshold, else No."""
        test_results = self.extract_test_results(delegation_outcome)
        return bool(np.mean([val for _, val in test_results.values()]) <= threshold)

    def aggregate_computation_results(self, delegation_outcome: ProtocolOutcome) -> _R:
        """Form of _T depends on the task. For BQP it should be a bool, whereas for OE a float."""
        computation_results = self.extract_computation_results(delegation_outcome)
        return self.aggregate(computation_results)

    def extract_computation_results(self, delegation_outcome: ProtocolOutcome) -> npt.NDArray[_T]:
        nrows = delegation_outcome.nrows
        row_idx = [row for row in range(nrows) if row not in delegation_outcome.test_rows]
        col_idx = [delegation_outcome.node_col_mapping[node] for node in self.output_nodes]
        output_outcomes = delegation_outcome.outcome_table[row_idx, col_idx]
        return self.analyze(output_outcomes)

    def extract_trap_results(self, delegation_outcome: ProtocolOutcome) -> dict[Row, tuple[Test, dict[Trap, TrapResult]]]:
        results: dict[Row, tuple[Test, dict[Trap, TrapResult]]] = {}

        for row, test in delegation_outcome.test_rows.items():
            trap_result: dict[Trap, TrapResult] = {}
            for trap in test.traps:
                trap_idx = [delegation_outcome.node_col_mapping[node] for node in trap]
                outcomes = delegation_outcome.outcome_table[row, trap_idx]
                trap_outcome = np.sum(outcomes) % 2 ^ (test.stabilizer.sign == -1)
                trap_result[trap] = TrapResult(trap_outcome)
            results[row] = test, trap_result

        return results

    def extract_test_results(self, delegation_outcome: ProtocolOutcome) -> dict[Row, tuple[Test, TestResult]]:
        results: dict[Row, tuple[Test, TestResult]] = {}

        trap_results = self.extract_trap_results(delegation_outcome)
        for row, (test, trap_result) in trap_results.items():
            results[row] = test, TestResult(all(trap_result.values()))

        return results


class BQPComp(Task[np.bool, np.bool]):
    """Class for the BQP computation task.
    Its analysis is: from a bitstring take a bit, hence the parameter type bool.
    Its aggragation is: given all these outcomes return the majority vote, a bool, hence the second type instance.
    """

    index: int

    def __init__(self, pattern: Pattern, index: int) -> None:  # Pattern here is something with flow and Ni=No
        self.index = index
        self.pattern, self.output_nodes = preprocess_pattern(
            pattern, PauliString([1] * len(pattern.output_nodes))
        )  # Measure everything on +X

    @override
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.bool]:
        """Return the target bit of a given Bitstring.

        Parameters
        ----------
        bs : Bitstring
            input bitstring, contains all outcomes.

        Returns
        -------
        bool
            Target bit.
        """
        return bs[:, self.index]

    @override
    def aggregate(self, comp_results: npt.NDArray[np.bool]) -> np.bool:
        """Return the majority vote of all computation outcomes.

        Parameters
        ----------
        comp_results : Bitstring
            Sequence of all computation outcomes (single bit), follows the ordering of the computation rounds, length is number of computation rounds.

        Note
        ----------
        An equal number of zeros and ones (a tie) returns False.

        """
        return 2 * np.sum(comp_results) > len(comp_results)


class ObservableEstimation(Task[np.int_, np.float64]):
    observable: Observable
    eps: float  # Currently not used

    def __init__(self, pattern: Pattern, observable: Observable, eps: float) -> None:
        self.observable = observable
        self.eps = eps
        self.pattern, self.output_nodes = preprocess_pattern(pattern, observable)

    @override
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.int_]:
        """Return the outcome (NOT the eigenvalue) of the observable given a Bitstring.
        The outcome is defined as the XOR of individual measuremeznts.

        Parameters
        ----------
        bs : Bitstring
            input bitstring, contains all outcomes.

        Returns
        -------
        int
            outcome of measuring the observable i.e. int for Pauli strings
        """
        return -2 * (np.sum(bs, axis=1) % 2) + 1

    @override
    def aggregate(self, comp_results: npt.NDArray[np.int_]) -> np.float64:
        """Return the final estimator of the expectation value as the mean of all obtained eigenvalues.

        Parameters
        ----------
        comp_results : Sequence[int]
            Sequence of all computation outcomes (eigenvalues), follows the ordering of the computation rounds, length is number of computation rounds.
        """
        return np.mean(comp_results)


def preprocess_pattern(pattern: Pattern, observable: PauliString) -> tuple[Pattern, list[int]]:
    """Modify a pattern by adding measurement commands to all output nodes."""
    classical_pattern = pattern.copy()
    output_nodes: list[int] = []

    # The order of Paulis in `observable` matches the order of `pattern.output_nodes`

    for onode, pauli in zip(pattern.output_nodes, observable, strict=True):
        if pauli in {1, 2, 3}:
            match pauli:
                case 1:  # X
                    measurement = PauliMeasurement.X
                case 2:  # Y
                    measurement = PauliMeasurement.Y
                case 3:  # Z
                    measurement = PauliMeasurement.Z
                case _:
                    assert_never(pauli)
            output_nodes.append(onode)
        else:
            measurement = PauliMeasurement.X

        classical_pattern.add(Command.M(node=onode, measurement=measurement))

    return classical_pattern, output_nodes
