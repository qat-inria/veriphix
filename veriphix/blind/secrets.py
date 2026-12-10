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

    from veriphix.blind.pattern import MeasuredNode, Node


@dataclass(frozen=True)
class SecretFlags:
    """Toggles for which blinding secrets are generated.

    See :meth:`Secrets.sample` for how each secret is drawn and why it is
    applied where it is.

    Attributes
    ----------
    r : bool
        Generate the ``Z`` one-time-pad ``r``, applied to every node so that
        every result, including a quantum output, is masked.
    a : bool
        Generate the ``X`` encryption ``a``, applied to every node so that
        input states and dummy values are hidden.
    theta : bool
        Generate the ``Z``-rotation ``theta``, applied to every measured node
        so that measurement angles are hidden.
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
        Nodes masked by the ``Z`` one-time-pad.
    a : frozenset[Node]
        Nodes encrypted by the ``X`` Pauli.
    theta : Mapping[MeasuredNode, Angle]
        The ``Z``-rotation angle of each measured node (``0`` when disabled).
    decoding_r : frozenset[Node]
        Nodes whose outcome (or quantum output) must be ``Z``-corrected by the
        Client, i.e. ``r(i) ^ a_N(i)`` where ``a_N(i)`` is the parity of the
        ``a`` bits of the neighbours of ``i``.
    """

    r: frozenset[Node]
    a: frozenset[Node]
    theta: Mapping[MeasuredNode, Angle]
    decoding_r: frozenset[Node]

    @classmethod
    def sample(
        cls, og: OpenGraph[_AM_co], flags: SecretFlags, rng: Generator | None = None, *, stacklevel: int = 1
    ) -> Secrets:
        r"""Draw uniformly random blinding secrets for an open graph.

        This is the most general blinding procedure: secrets are drawn in the same
        fashion for both computation and test rounds (which may include dummies).
        Each enabled secret is uniform: an ``r`` and an ``a`` bit per node, and a
        ``theta`` in multiples of :math:`\pi/4` per measured node.

        ``X^a`` is applied to every node, not just input nodes, so that it hides
        dummy values. It is compensated on measured nodes by :meth:`blind_angle`
        and propagates through the ``CZ`` gates as a ``Z`` on neighbours.
        ``Z^r`` is applied quantumly in :meth:`blind_state` rather than as an
        :math:`r\pi` angle shift, so that unmeasured output nodes are masked too.
        Hence ``decoding_r = r ^ a_N``, with ``a_N(i)`` the parity of the ``a``
        bits of the neighbours of ``i``, and a quantum output ``i`` carries the
        pad :math:`X^{a(i)} Z^{r(i) \oplus a_N(i)}`.

        Secrets are drawn in the order ``r``, ``a``, ``theta``, and disabled ones
        consume no randomness.

        Parameters
        ----------
        og : OpenGraph
            The open graph of the pattern to blind.
        flags : SecretFlags
            Which secrets to generate. Disabled ``r`` and ``a`` are empty and
            disabled ``theta`` is ``0`` on every measured node.
        rng : Generator, optional
            Random number generator. If ``None``, graphix's default generator
            is used and a warning is emitted.
        stacklevel : int, optional
            Stack level of that warning, relative to the caller of this method.
            Ignored when ``rng`` is given.

        Returns
        -------
        Secrets
            The sampled secrets.
        """
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        r: frozenset[Node] = frozenset(node for node in og.graph.nodes if rng.integers(2)) if flags.r else frozenset()
        a: frozenset[Node] = frozenset(node for node in og.graph.nodes if rng.integers(2)) if flags.a else frozenset()
        theta = {node: rng.integers(8) * ANGLE_PI / 4 if flags.theta else 0 for node in og.measurements}
        a_neigh = frozenset(node for node in og.graph.nodes if sum(j in a for j in og.graph.neighbors(node)) % 2)
        return cls(r=r, a=a, theta=theta, decoding_r=r ^ a_neigh)

    def blind_state(self, node: Node, one_qubit_state: PlanarState) -> Statevector:  # type state as PlanarState
        """Apply the secret-dependent blinding to a single prepared qubit.

        The unblinded ``one_qubit_state`` is the secret-independent state of the
        round: the input state or ``|+>`` in computation rounds, a stabilizer
        eigenstate (possibly a dummy) in test rounds. The blinding applies
        ``Z(theta) Z^r X^a`` on top of it, i.e. in order the ``X`` encryption
        ``a``, the ``Z`` one-time-pad ``r``, then the ``theta`` Z-rotation.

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
        if node in self.r:
            sv.evolve_single(op=Pauli.Z.matrix, qubit=0)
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
        r"""Return the blinded measurement angle :math:`(-1)^a \phi + \theta`.

        The sign flip compensates the ``X`` encryption of the node and the
        rotation ``theta`` hides the angle from the Server.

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
        return phase * angle + self.theta[node]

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
