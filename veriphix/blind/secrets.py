"""Blinding secrets of the Client in the delegated MBQC protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from graphix import ANGLE_PI, OpenGraph, Pauli, Sign, Statevector, angle_to_rad
from graphix.measurements import toggle_outcome
from graphix.rng import ensure_rng

if TYPE_CHECKING:
    from collections.abc import Mapping

    from graphix import PlanarState
    from graphix.fundamentals import Angle, ParameterizedAngle
    from graphix.measurements import Outcome
    from graphix.opengraph import _AM_co
    from numpy.random import Generator

    from veriphix.blind.pattern import InputNode, MeasuredNode, Node


@dataclass(frozen=True)
class SecretFlags:
    """Toggles for which blinding secrets are generated.

    Attributes
    ----------
    r : bool
        Generate the one-time-pad ``r``, which shifts the measurement angle of
        a node by ``pi`` and thus masks its outcome.
    a : bool
        Generate the ``X``-Pauli encryption, only meaningful on input nodes.
    theta : bool
        Generate the ``Z``-rotation encryption applied to every measured node.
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

    Attributes
    ----------
    r : frozenset[Node]
        Nodes whose measurement angle is shifted by ``pi``, which flips their
        outcome. ``r`` has no effect on unmeasured output nodes.
    a : frozenset[InputNode]
        Input nodes encrypted by the ``X`` Pauli.
    theta : Mapping[MeasuredNode, Angle]
        The ``Z``-rotation angle of each measured node (``0`` when disabled).
    decoding_r : frozenset[Node]
        Nodes whose returned outcome must be flipped by the Client, i.e.
        ``r(i) ^ a_N(i)`` where ``a_N(i)`` is the parity of the ``a`` secrets
        of the neighbours of ``i``.
    """

    r: frozenset[Node]
    a: frozenset[InputNode]
    theta: Mapping[MeasuredNode, Angle]
    decoding_r: frozenset[Node]

    @classmethod
    def sample(
        cls, og: OpenGraph[_AM_co], flags: SecretFlags, rng: Generator | None = None, *, stacklevel: int = 1
    ) -> Secrets:
        """Draw uniformly random secrets for an open graph.

        Parameters
        ----------
        og : OpenGraph
            The open graph of the pattern to blind.
        flags : SecretFlags
            Which secrets to generate. Disabled ``r`` and ``a`` are empty and
            disabled ``theta`` is ``0`` on every measured node.
        rng : Generator, optional
            Random number generator. A fresh one is created if ``None``.
        stacklevel : int, optional
            Stack level for the warning emitted when ``rng`` is ``None``.

        Returns
        -------
        Secrets
            The sampled secrets, with ``decoding_r`` precomputed.
        """
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        r: frozenset[int] = frozenset(node for node in og.graph.nodes if rng.integers(2)) if flags.r else frozenset()
        a: frozenset[int] = frozenset(node for node in og.input_nodes if rng.integers(2)) if flags.a else frozenset()
        theta = {node: rng.integers(8) * ANGLE_PI / 4 if flags.theta else 0 for node in og.measurements}
        a_neigh = frozenset(node for node in og.graph.nodes if sum(j in a for j in og.graph.neighbors(node)) % 2)
        return cls(r=r, a=a, theta=theta, decoding_r=r ^ a_neigh)

    def blind_state(self, node: Node, one_qubit_state: PlanarState) -> Statevector:  # type state as PlanarState
        """Apply the secret-dependent blinding to a single prepared qubit.

        The unblinded ``one_qubit_state`` is the secret-independent computation state (the
        input state for input nodes, ``|+>`` otherwise). The blinding applies, in
        order, ``Z(theta) X^a`` on top of it: the ``X`` encryption ``a``
        (input nodes only), then the ``theta`` Z-rotation. The one-time-pad
        ``r`` is applied classically to the measurement angle, see :meth:`blind_angle`.

        Parameters
        ----------
        node : Node
            The node whose secrets are used.
        one_qubit_state : PlanarState
            The unblinded single-qubit state.

        Returns
        -------
        Statevector
            The blinded single-qubit state.
        """
        sv = Statevector(data=one_qubit_state, nqubit=1)
        if node in self.a:
            sv.evolve_single(op=Pauli.X.matrix, qubit=0)
        if theta := self.theta.get(node):
            sv.evolve_single(op=np.diag([1, np.exp(1j * angle_to_rad(theta))]).astype(np.complex128), qubit=0)
        return sv

    def blind_state_mapping(self, states_mapping: Mapping[Node, PlanarState]) -> dict[Node, Statevector]:
        """Apply :meth:`blind_state` to the state of every node.

        Parameters
        ----------
        states_mapping : Mapping[Node, PlanarState]
            The unblinded state of each node.

        Returns
        -------
        dict[Node, Statevector]
            The blinded state of each node.
        """
        return {node: Statevector(self.blind_state(node, state)) for node, state in states_mapping.items()}

    def blind_angle(self, node: Node, angle: ParameterizedAngle) -> ParameterizedAngle:
        r"""Return the blinded measurement angle :math:`(-1)^a \phi + \theta + r \pi`.

        The sign flip compensates the ``X`` encryption of the node, the rotation
        ``theta`` hides the angle from the Server and the shift :math:`r \pi`
        flips the outcome, which is undone by :meth:`decode_outcome`.

        Parameters
        ----------
        node : Node
            The measured node.
        angle : ParameterizedAngle
            The unblinded angle :math:`\phi`.

        Returns
        -------
        ParameterizedAngle
            The blinded angle.
        """
        phase = Sign.minus_if(node in self.a)
        blind_angle = phase * angle + self.theta[node]
        if node in self.r:
            blind_angle += ANGLE_PI
        return blind_angle

    def decode_outcome(self, node: Node, outcome: Outcome) -> Outcome:
        """Return the outcome returned by the Server, flipped if ``node`` is in :attr:`decoding_r`.

        Parameters
        ----------
        node : Node
            The measured node.
        outcome : Outcome
            The outcome returned by the Server.

        Returns
        -------
        Outcome
            The decoded outcome.
        """
        return toggle_outcome(outcome) if node in self.decoding_r else outcome
