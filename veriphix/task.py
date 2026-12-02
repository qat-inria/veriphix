"""Computational tasks delegated in a verification protocol.

A task specifies how the outcomes of the computation rounds are post-processed
and how the test rounds are evaluated. The available tasks are BQP decision
problems (rVBQC) and observable estimation (without error mitigation).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import assert_never, override

import numpy as np
import numpy.typing as npt
from graphix import Command, Pattern, PauliMeasurement

from veriphix.verify.strategy import Test

type Node = int

from stim import PauliString

type Observable = PauliString  # placeholder
type Row = int
type Col = int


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


class Task[_T: np.generic, _R: np.generic](ABC):  # noqa: UP049
    """Abstract base class for tasks.

    A task post-processes the outcomes of the computation rounds of a
    :class:`ProtocolOutcome`. Test rounds are evaluated by the verification protocol.

    Type Parameters
    ---------------
    _T : np.generic
        Result of a single computation round.
    _R : np.generic
        Result aggregated over all computation rounds.

    Attributes
    ----------
    pattern : Pattern
        The pattern to delegate, with every output node measured.
    output_nodes : list[int]
        The nodes whose outcomes are post-processed.
    """

    pattern: Pattern  # pattern without outputs
    output_nodes: list[int]

    @abstractmethod
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[_T]:
        """Return the result of each computation round.

        Parameters
        ----------
        bs : npt.NDArray[np.bool]
            Outcomes of :attr:`output_nodes`, with one row per computation round.

        Returns
        -------
        npt.NDArray[_T]
            The result of each round.
        """
        ...

    @abstractmethod
    def aggregate(self, comp_results: npt.NDArray[_T]) -> _R:
        """Combine the results of all computation rounds.

        Parameters
        ----------
        comp_results : npt.NDArray[_T]
            The result of each computation round.

        Returns
        -------
        _R
            The aggregated result.
        """
        ...

    def aggregate_computation_results(self, delegation_outcome: ProtocolOutcome) -> _R:
        """Return the aggregated result of the computation rounds.

        Parameters
        ----------
        delegation_outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        _R
            The aggregated result.
        """
        computation_results = self.extract_computation_results(delegation_outcome)
        return self.aggregate(computation_results)

    def extract_computation_results(self, delegation_outcome: ProtocolOutcome) -> npt.NDArray[_T]:
        """Return the result of each computation round.

        Parameters
        ----------
        delegation_outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        npt.NDArray[_T]
            The result of each computation round, in the order of the rows.
        """
        nrows = delegation_outcome.nrows
        row_idx = [row for row in range(nrows) if row not in delegation_outcome.test_rows]
        col_idx = [delegation_outcome.node_col_mapping[node] for node in self.output_nodes]
        output_outcomes = delegation_outcome.outcome_table[np.ix_(row_idx, col_idx)]
        return self.analyze(output_outcomes)


class BQPComp(Task[np.bool, np.bool]):
    """BQP decision task.

    Each computation round returns the outcome of one output node, and the
    decision is the majority vote over computation rounds. Every output node
    is measured in the ``X`` basis.

    Parameters
    ----------
    pattern : Pattern
        The pattern of the computation.
    index : int
        Position, in the pattern's output nodes, of the node encoding the decision.
    """

    index: int

    def __init__(self, pattern: Pattern, index: int) -> None:  # Pattern here is something with flow and Ni=No
        self.index = index
        self.pattern, self.output_nodes = preprocess_pattern(
            pattern, PauliString([1] * len(pattern.output_nodes))
        )  # Measure everything on +X

    @override
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.bool]:
        """Return the outcome of the decision node in each round.

        Parameters
        ----------
        bs : npt.NDArray[np.bool]
            Outcomes of :attr:`output_nodes`, with one row per computation round.

        Returns
        -------
        npt.NDArray[np.bool]
            The decision bit of each round.
        """
        return bs[:, self.index]

    @override
    def aggregate(self, comp_results: npt.NDArray[np.bool]) -> np.bool:
        """Return the majority vote of the decision bits.

        Parameters
        ----------
        comp_results : npt.NDArray[np.bool]
            The decision bit of each computation round.

        Returns
        -------
        np.bool
            The majority bit. A tie returns ``False``.
        """
        return 2 * np.sum(comp_results) > len(comp_results)


class ObservableEstimation(Task[np.int_, np.float64]):
    """Estimation of the expectation value of a Pauli observable on the output state.

    Each output node is measured in the basis of its Pauli in the observable
    (``X`` for the identity). Only the nodes with a non-identity Pauli are post-processed.

    Parameters
    ----------
    pattern : Pattern
        The pattern of the computation.
    observable : Observable
        The Pauli observable, ordered as the pattern's output nodes.
    eps : float
        Target precision (currently unused).
    """

    observable: Observable
    eps: float  # Currently not used

    def __init__(self, pattern: Pattern, observable: Observable, eps: float) -> None:
        self.observable = observable
        self.eps = eps
        self.pattern, self.output_nodes = preprocess_pattern(pattern, observable)

    @override
    def analyze(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.int_]:
        """Return the eigenvalue of the observable measured in each round.

        The eigenvalue is ``(-1)^p``, where ``p`` is the parity of the outcomes.

        Parameters
        ----------
        bs : npt.NDArray[np.bool]
            Outcomes of :attr:`output_nodes`, with one row per computation round.

        Returns
        -------
        npt.NDArray[np.int_]
            The eigenvalue, ``+1`` or ``-1``, of each round.
        """
        return -2 * (np.sum(bs, axis=1) % 2) + 1

    @override
    def aggregate(self, comp_results: npt.NDArray[np.int_]) -> np.float64:
        """Return the mean of the eigenvalues, an estimator of the expectation value.

        Parameters
        ----------
        comp_results : npt.NDArray[np.int_]
            The eigenvalue of each computation round.

        Returns
        -------
        np.float64
            The estimated expectation value.
        """
        return np.mean(comp_results)


def preprocess_pattern(pattern: Pattern, observable: PauliString) -> tuple[Pattern, list[int]]:
    """Return a copy of ``pattern`` in which every output node is measured.

    Each output node is measured in the basis of its Pauli in ``observable``,
    or in the ``X`` basis for the identity.

    Parameters
    ----------
    pattern : Pattern
        The pattern of the computation.
    observable : PauliString
        One Pauli per output node, ordered as ``pattern.output_nodes``.

    Returns
    -------
    Pattern
        The pattern without output nodes.
    list[int]
        The output nodes with a non-identity Pauli.
    """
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
