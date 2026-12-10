"""Computational tasks delegated in a verification protocol.

A task specifies how the outcomes of the computation rounds are post-processed.
The available tasks are BQP decision problems (rVBQC) and observable estimation
(without error mitigation).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, assert_never, override

import numpy as np
import numpy.typing as npt
from graphix import Axis, Command, Pattern, PauliMeasurement, PauliString

if TYPE_CHECKING:
    from veriphix.outcome import ProtocolOutcome

    type Observable = PauliString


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

    pattern: Pattern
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

    def aggregate_computation_results(self, outcome: ProtocolOutcome) -> _R:
        """Return the aggregated result of the computation rounds.

        Parameters
        ----------
        outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        _R
            The aggregated result.
        """
        computation_results = self.extract_computation_results(outcome)
        return self.aggregate(computation_results)

    def extract_computation_results(self, outcome: ProtocolOutcome) -> npt.NDArray[_T]:
        """Return the result of each computation round.

        Parameters
        ----------
        outcome : ProtocolOutcome
            The outcomes of the protocol.

        Returns
        -------
        npt.NDArray[_T]
            The result of each computation round, in the order of the rows.
        """
        nrows = outcome.nrows
        row_idx = [row for row in range(nrows) if row not in outcome.test_rows]
        col_idx = [outcome.node_col_mapping[node] for node in self.output_nodes]
        output_outcomes = outcome.outcome_table[np.ix_(row_idx, col_idx)]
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
            pattern, PauliString.from_str("X" * len(pattern.output_nodes))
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
            The majority vote outcome. `True` if strictly higher than half
            of the decision bits equal 1. A tie results in `False`
        """
        return np.sum(comp_results) > len(comp_results) / 2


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

    def __init__(self, pattern: Pattern, observable: str, eps: float) -> None:
        self.observable = PauliString.from_str(observable)
        self.eps = eps
        self.pattern, self.output_nodes = preprocess_pattern(pattern, self.observable)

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
        # int cast can be removed once array multiplication is added in Sign
        return int(self.observable.sign) * (-2 * (np.sum(bs, axis=1) % 2) + 1)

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


def preprocess_pattern(pattern: Pattern, observable: Observable) -> tuple[Pattern, list[int]]:
    """Return a copy of ``pattern`` in which every output node is measured.

    The returned pattern has no output nodes. Each output node is measured
    according to its Pauli in ``observable``:

    - ``X`` or ``Y``: the node is measured in that basis.
    - ``Z``: a Hadamard gadget is attached to the node. The node is measured
      in the ``X`` basis and a new node, ``max(nodes) + 1``, takes its place
      as output. The new node is then measured in the ``X`` basis. The outcome
      equals that of a ``Z`` measurement on the original node.
    - Identity: the node is measured in the ``X`` basis and its outcome is
      discarded.

    ``pattern`` is not modified.

    Parameters
    ----------
    pattern : Pattern
        The pattern of the computation.
    observable : Observable
        One Pauli per output node, ordered as ``pattern.output_nodes``.
        Its sign is ignored.

    Returns
    -------
    Pattern
        A copy of ``pattern`` with every output node measured and a Hadamard
        gadget for each ``Z``.
    list[int]
        The nodes whose outcomes give the eigenvalue of the observable, in the
        order of ``pattern.output_nodes``. These are the output node itself for
        ``X`` and ``Y``, the new node for ``Z``, and nothing for the identity.

    Raises
    ------
    ValueError
        If the length of ``observable`` differs from the number of output nodes.
    """
    classical_pattern = pattern.copy()
    output_nodes: list[int] = []

    # The order of Paulis in `observable` matches the order of `pattern.output_nodes`

    hadamard_pattern = Pattern(
        input_nodes=[0], output_nodes=[1], cmds=[Command.N(1), Command.E((0, 1)), Command.M(0), Command.X(1, {0})]
    )

    axes: list[Axis | None] = [observable.axes.get(i) for i in range(observable.dim)]
    for onode, axis in zip(pattern.output_nodes, axes, strict=True):
        match axis:
            case Axis.X | Axis.Y:
                output_nodes.append(onode)
                classical_pattern.add(Command.M(node=onode, measurement=PauliMeasurement(axis)))
            case Axis.Z:
                # Transpile measurement to the XY plane by applying a Hadamard, then reindex node
                new_node = max(classical_pattern.nodes()) + 1
                classical_pattern, _ = classical_pattern.compose(hadamard_pattern, mapping={0: onode, 1: new_node})

                output_nodes.append(new_node)
                classical_pattern.add(Command.M(node=new_node, measurement=PauliMeasurement.X))
            case None:
                # Identity case -> measure node in X and don't add it to outputs
                classical_pattern.add(Command.M(node=onode, measurement=PauliMeasurement.X))
            case _:
                assert_never(axis)

    return classical_pattern, output_nodes
