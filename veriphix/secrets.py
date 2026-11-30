from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from graphix import OpenGraph, angle_to_rad
from graphix.fundamentals import ANGLE_PI
from graphix.pauli import Pauli
from graphix.rng import ensure_rng
from graphix.sim.statevec import Statevector

if TYPE_CHECKING:
    from collections.abc import Mapping

    from graphix.fundamentals import Angle
    from graphix.opengraph import _AM_co
    from graphix.states import State
    from numpy.random import Generator

    from veriphix.client import InputNode, MeasuredNode, Node


@dataclass(frozen=True)
class SecretFlags:
    """Toggles for which blinding secrets are generated.

    - ``r``: the one-time-pad applied to every node, so that every result
      (including a quantum output) is masked.
    - ``a``: the ``X``-Pauli encryption, only meaningful on input nodes.
    - ``theta``: the ``Z``-rotation encryption applied to every measured node.
    """

    r: bool = True
    a: bool = True
    theta: bool = True


@dataclass(frozen=True)
class Secrets:
    """Blinding secrets of a single run, drawn with :meth:`sample`.

    Boolean secrets are stored as the set of nodes for which the secret bit is
    ``1``, so that ``node in secrets.r`` reads as "the bit ``r`` of ``node`` is
    set". Disabled secrets are simply empty.

    - ``r``: nodes whose outcome is masked by the ``Z`` one-time-pad.
    - ``a``: input nodes encrypted by the ``X`` Pauli.
    - ``theta``: the ``Z``-rotation angle of each measured node (``0`` when
      disabled).
    - ``decoding_r``: nodes whose returned outcome must be flipped by the
      Client, i.e. ``r(i) ^ a_N(i)`` where ``a_N(i)`` is the parity of the ``a``
      secrets of the neighbours of ``i``.
    """

    r: frozenset[Node]
    a: frozenset[InputNode]
    theta: Mapping[MeasuredNode, Angle]
    decoding_r: frozenset[Node]

    @classmethod
    def sample(
        cls, og: OpenGraph[_AM_co], flags: SecretFlags, rng: Generator | None = None, *, stacklevel: int = 1
    ) -> Secrets:
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        r = frozenset(node for node in og.graph.nodes if rng.integers(2)) if flags.r else frozenset()
        a = frozenset(node for node in og.input_nodes if rng.integers(2)) if flags.a else frozenset()
        theta = {node: rng.integers(8) * ANGLE_PI / 4 if flags.theta else 0 for node in og.measurements}
        a_neigh = frozenset(node for node in og.graph.nodes if sum(j in a for j in og.graph.neighbors(node)) % 2)
        return cls(r=r, a=a, theta=theta, decoding_r=r ^ a_neigh)

    def blind_qubit(self, node: Node, state: State) -> Statevector:
        """Apply the secret-dependent blinding to a single prepared qubit.

        The unblinded ``state`` is the secret-independent computation state (the
        input state for input nodes, ``|+>`` otherwise). The blinding applies, in
        order, ``Z(theta) Z(r) X(a)`` on top of it: the ``X`` encryption ``a``
        (input nodes only), the ``Z`` one-time-pad ``r``, then the ``theta``
        Z-rotation.
        """
        sv = Statevector(data=state, nqubit=1)
        if theta := self.theta.get(node):
            sv.evolve_single(op=np.diag([1, np.exp(1j * angle_to_rad(theta))]).astype(np.complex128), qubit=0)
        if node in self.a:
            sv.evolve_single(op=Pauli.X.matrix, qubit=0)
        if node in self.r:
            sv.evolve_single(op=Pauli.Z.matrix, qubit=0)
        return sv
