from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pytest
from graphix import ANGLE_PI, Measurement, OpenGraph, PlanarState, Plane, Statevector
from numpy.random import PCG64, Generator

from veriphix import Secrets
from veriphix.blind import SecretFlags

if TYPE_CHECKING:
    from graphix.fundamentals import Angle

ALL_FLAGS = [SecretFlags(r=r, a=a, theta=theta) for r, a, theta in itertools.product((False, True), repeat=3)]


def make_open_graph() -> OpenGraph[Measurement]:
    """Two input nodes sharing neighbours, so that ``a_N`` parities of 0, 1 and 2 all occur."""
    graph: nx.Graph[int] = nx.Graph([(0, 2), (1, 2), (0, 3), (2, 4), (3, 4)])
    measurements = {node: Measurement.XY(0) for node in (0, 1, 2, 3)}
    return OpenGraph(graph=graph, input_nodes=[0, 1], output_nodes=[4], measurements=measurements)


def xy_plus(angle: Angle) -> Statevector:
    """Return the ``+`` eigenstate of the XY-plane measurement at ``angle``."""
    return Statevector(PlanarState(Plane.XY, angle))


@pytest.mark.parametrize("flags", ALL_FLAGS)
@pytest.mark.parametrize("jumps", range(1, 5))
def test_sample_respects_flags(fx_bg: PCG64, flags: SecretFlags, jumps: int) -> None:
    og = make_open_graph()
    rng = Generator(fx_bg.jumped(jumps))
    secrets = Secrets.sample(og, flags, rng)

    assert secrets.a <= set(og.graph.nodes)  # this checks nothing
    # TODO add a test that checks that non-input nodes may get an a bit.
    assert secrets.theta.keys() == og.measurements.keys()
    assert flags.r or not secrets.r
    assert flags.a or not secrets.a
    possible_angles = {k * ANGLE_PI / 4 for k in range(8)}
    assert all(theta in possible_angles for theta in secrets.theta.values())
    assert flags.theta or not any(secrets.theta.values())


@pytest.mark.parametrize("flags", ALL_FLAGS)
@pytest.mark.parametrize("jumps", range(1, 5))
def test_decoding_r(fx_bg: PCG64, flags: SecretFlags, jumps: int) -> None:
    """``decoding_r`` is ``r xor (A @ a) mod 2``, with ``A`` the adjacency matrix."""
    og = make_open_graph()
    rng = Generator(fx_bg.jumped(jumps))
    nodes = sorted(og.graph.nodes)
    adjacency = nx.to_numpy_array(og.graph, nodelist=nodes).astype(np.int_, copy=False)

    secrets = Secrets.sample(og, flags, rng)
    r = np.array([node in secrets.r for node in nodes], dtype=np.int_)
    a = np.array([node in secrets.a for node in nodes], dtype=np.int_)
    expected = (r + adjacency @ a) % 2
    assert {node for node, bit in zip(nodes, expected, strict=True) if bit} == secrets.decoding_r


@pytest.mark.parametrize(
    ("a", "r", "theta"), list(itertools.product((False, True), (False, True), (0, 3 * ANGLE_PI / 4)))
)
def test_blind_qubit_is_compensated(fx_rng: Generator, a: bool, r: bool, theta: float) -> None:
    """Measuring the blinded qubit at ``(-1)^a phi + theta`` and flipping by ``r``
    reproduces the outcome statistics of measuring the unblinded qubit at ``phi``.
    """
    node = 0
    secrets = Secrets(
        r=frozenset({node} if r else ()),
        a=frozenset({node} if a else ()),
        theta={node: theta},
        decoding_r=frozenset(),
    )
    state = PlanarState(Plane.XY, fx_rng.uniform(0, 2))
    phi = fx_rng.uniform(0, 2)

    blinded = secrets.blind_state(node, state)
    delta = (-phi if a else phi) + theta
    p_plus_blinded = xy_plus(delta).fidelity(blinded)
    p_plus_decoded = 1 - p_plus_blinded if r else p_plus_blinded
    p_plus_ref = xy_plus(phi).fidelity(Statevector(state))
    assert p_plus_decoded == pytest.approx(p_plus_ref)
