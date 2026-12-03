"""Client-side preparation method for delegated MBQC runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

from graphix.simulator import PrepareMethod

if TYPE_CHECKING:
    from typing import TypeVar

    from graphix.command import BaseN
    from graphix.sim.base_backend import Backend
    from graphix.sim.statevec import Statevector
    from numpy.random import Generator

    from veriphix.pattern import Node

    _StateT = TypeVar("_StateT")


@dataclass
class DelegatePrepareMethod(PrepareMethod):
    """Prepare method in a delegated run.

    Nodes are initialized in the blinded states sent by the Client, regardless
    of the state specified by the preparation command.

    Attributes
    ----------
    preparation_bank : dict[Node, Statevector]
        The blinded single-qubit state of every node of the graph, including inputs.
    """

    preparation_bank: dict[Node, Statevector]

    def prepare_node(self, backend: Backend[_StateT], node: Node) -> None:
        """Add ``node`` to ``backend`` in its state from :attr:`preparation_bank`.

        Parameters
        ----------
        backend : Backend
            The Server's backend.
        node : Node
            The node to prepare.
        """
        backend.add_nodes(nodes=[node], data=self.preparation_bank[node])

    @override
    def prepare(self, backend: Backend[_StateT], cmd: BaseN, rng: Generator | None = None) -> None:
        """Prepare the node of ``cmd`` in its state from :attr:`preparation_bank`.

        Parameters
        ----------
        backend : Backend
            The Server's backend.
        cmd : BaseN
            The preparation command. Its ``state`` field is ignored.
        rng : Generator, optional
            Unused.
        """
        self.prepare_node(backend, cmd.node)
