"""Decoded outcomes of all rounds of a protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

    from veriphix.blind.pattern import Node
    from veriphix.delegate.delegate import RunResult
    from veriphix.verify import Test
    from veriphix.verify.protocol import TestOr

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

    @classmethod
    def from_results(cls, results: Iterable[TestOr[RunResult]], nodes: Iterable[Node]) -> ProtocolOutcome:
        """Collect the decoded outcomes of each round into a table.

        Parameters
        ----------
        results : Iterable[TestOr[RunResult]]
            The decoded outcomes of each round, in order. Test rounds come
            paired with their test.
        nodes : Iterable[Node]
            The nodes of the pattern, one column each, sorted by node. A node
            missing from a round's outcomes (a quantum output) is stored as ``0``.

        Returns
        -------
        ProtocolOutcome
            One row per round of ``results``.
        """
        sorted_nodes = sorted(nodes)
        rows: list[list[bool]] = []
        test_rows: dict[Row, Test] = {}

        for row, item in enumerate(results):
            match item:
                case dict():
                    result = item
                case result, test:
                    test_rows[row] = test
            rows.append([bool(result.get(node, 0)) for node in sorted_nodes])

        outcome_table = np.array(rows, dtype=np.bool).reshape(len(rows), len(sorted_nodes))
        node_col_mapping = {node: col for col, node in enumerate(sorted_nodes)}
        return cls(outcome_table, test_rows, node_col_mapping)

    @property
    def nrows(self) -> int:
        """Number of rounds."""
        return len(self.outcome_table)
