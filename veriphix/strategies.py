from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property, reduce
from operator import mul
from typing import TYPE_CHECKING, Callable, override

import networkx as nx
import stim
from graphix.fundamentals import Axis
from graphix.rng import ensure_rng
from stim import PauliString

type Trap = frozenset[int]
type Node = int
type Graph = nx.Graph[int]

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from collections.abc import Set as AbstractSet
    from typing import Literal, TypeVar

    from numpy.random import Generator

    _T = TypeVar("_T")


@dataclass(frozen=True)
class Test:
    graph: Graph
    traps: frozenset[Trap]
    meas_basis: Axis = field(default=Axis.X)

    @cached_property  # It seems that we are calling .stablizer once
    def stabilizer(self) -> PauliString:
        return build_stabilizer(self.traps, self.graph, self.meas_basis)


def get_graph_clifford_structure(graph: Graph) -> stim.Tableau:
    circuit = stim.Circuit()
    for edge in graph.edges:
        i, j = edge
        circuit.append_from_stim_program_text(f"CZ {i} {j}")
    return circuit.to_tableau()


def merge(strings: list[PauliString]) -> PauliString:
    n = len(strings)
    l = len(strings[0])
    common_string = strings[0]
    for i in range(1, n):
        common_string.sign *= strings[i].sign
        for j in range(l):
            if (common_string[j] != 0 and strings[i][j] != 0) and (common_string[j] != strings[i][j]):
                raise ValueError("Traps are not compatible.")
            if common_string[j] == 0 and strings[i][j] != 0:
                common_string[j] = strings[i][j]
    return common_string


def disjoint_sets(sets: Iterable[AbstractSet[_T]]) -> bool:
    """Check whether given sets are pairwise disjoint."""
    seen: set[_T] = set()
    for s in sets:
        if seen & s:
            return False
        seen |= s
    return True


# [MUN] TODO: Check if we can use Graphix PauliString to drop stim dep.
def build_stabilizer(traps: frozenset[Trap], graph: Graph, measurement_basis: Axis = Axis.X) -> PauliString:
    """Generate the stabilizer S whose eigenstate to prepare given a trap.
    eg for traps measured in X: 
    .. math:: S = U_{CZ}^{-1} XXIXXXI

    Parameters
    ----------
    traps : frozenset[Trap]
        traps to measure
    graph : Graph
        entanglement graph
    measurement_basis : Axis, optional
        basis in which to measure the traps, by default Axis.X

    Returns
    -------
    PauliString
        the equivalent stabilizer before the CZ network 
    """

    nqubits = len(graph.nodes)
    clifford_structure = get_graph_clifford_structure(graph)

    # Registry of Axis objects and their string labels, for stim compliance
    axis_labels: dict[Axis, Literal["X", "Y", "Z"]] = {
        Axis.X: "X",
        Axis.Y: "Y",
        Axis.Z: "Z",
    }

    # Build the PauliStrings representing the individual measurement of each trap qubit
    measurement_strings = [
        PauliString([axis_labels[measurement_basis] if i in trap else "I" for i in range(nqubits)]) for trap in traps
    ]

    # Conjugate each measurement
    conjugated_measurements = [clifford_structure.inverse()(meas) for meas in measurement_strings]
    return merge(conjugated_measurements)


class TestSampler(ABC):
    """Base class for test samplers."""

    @abstractmethod
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        pass


@dataclass
class EnumeratedTestSampler(TestSampler):
    tests: Sequence[Test]

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        return self.tests[int(rng.integers(len(self.tests)))]


@dataclass
class RandomTestSampler(TestSampler):
    graph: Graph

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        nodes = self.graph.nodes
        n = len(nodes)
        # The probability of needing more than k iterations is 2**(-n * k),
        # so the probability of iterating multiple times decreases exponentially.
        while True:
            bits = rng.integers(0, 2, size=n, dtype=bool)
            if bits.any():
                break
        random_nodes: frozenset[int] = frozenset(node for node, b in zip(nodes, bits, strict=True) if b)

        return Test(graph=self.graph, traps=frozenset({random_nodes}))


class GraphStabilizer:
    def __init__(self, node_indices: set[int], string: PauliString) -> None:
        self.node_indices = node_indices
        self.string = string

    def __mul__(self, other: GraphStabilizer) -> GraphStabilizer:
        return GraphStabilizer(
            node_indices=self.node_indices ^ other.node_indices,
            string=self.string * other.string,
        )


# One way of searching for a pair of odd-degree nodes connected by even-degree nodes
def odd_pair_generators_bfs(
    graph: Graph,
    stabdict: dict[int, GraphStabilizer],
    rfull: GraphStabilizer,
) -> list[GraphStabilizer]:
    """Find R\\(u,w) generators for all pairs of odd-degree nodes using a BFS spanning tree.

    Builds a spanning tree of odd-degree nodes by doing BFS over the whole graph.
    Even-degree nodes are traversed transparently; each time the BFS reaches a new
    odd-degree node w from a current odd-degree source src, the path src→…→w (whose
    interior nodes are all even-degree by BFS construction) defines one generator
    R\\(src,w) = Rfull x S_src x … x S_w.

    Produces exactly |odd|-1 generators per connected component, i.e. one per edge of
    the spanning tree of odd-degree nodes. Time complexity: O(|V| + |E|).

    Parameters
    ----------
    graph : nx.Graph
        The resource graph.
    stabdict : dict[int, GraphStabilizer]
        Per-node canonical stabilizers S_v.
    rfull : GraphStabilizer
        Product of all S_v (Rfull).

    Returns
    -------
    list[GraphStabilizer]
        The R\\(u,w) generators, one per spanning-tree edge of odd-degree nodes.
    """
    odd_nodes_set = {v for v, degree in graph.degree if degree % 2 == 1}
    visited: set[int] = set()
    pred: dict[int, int] = {}
    odd_source: dict[int, int] = {}
    generators: list[GraphStabilizer] = []

    for start in odd_nodes_set:
        if start in visited:
            continue
        visited.add(start)
        odd_source[start] = start
        queue: deque[int] = deque([start])
        while queue:
            u = queue.popleft()
            for w in graph.neighbors(u):
                if w in visited:
                    continue
                pred[w] = u
                visited.add(w)
                queue.append(w)
                if w in odd_nodes_set:
                    odd_source[w] = w
                    src = odd_source[u]
                    path: list[int] = []
                    node: int = w
                    while node != src:
                        path.append(node)
                        node = pred[node]
                    path.append(src)
                    path.reverse()
                    generators.append(reduce(mul, (stabdict[v] for v in path), rfull))
                else:
                    odd_source[w] = odd_source[u]

    return generators


type OddPairGeneratorFn = Callable[
    [Graph, dict[int, GraphStabilizer], GraphStabilizer],
    list[GraphStabilizer],
]


class VerificationStrategy(ABC):
    """Base class for verification strategies."""

    @abstractmethod
    def build_sampler(self, graph: Graph) -> TestSampler:
        pass


@dataclass
class DummylessV2(VerificationStrategy):
    odd_pair_generator: OddPairGeneratorFn = odd_pair_generators_bfs

    @override
    def build_sampler(self, graph: Graph) -> EnumeratedTestSampler:
        # Step 1: build per-node GraphStabilizers (dict keyed by node id)
        stabdict: dict[int, GraphStabilizer] = {
            node: GraphStabilizer(
                node_indices={node},
                string=build_stabilizer(traps=frozenset({frozenset({node})}), graph=graph),
            )
            for node in graph.nodes
        }

        # Step 2: Rfull = product of all S_v
        n_qubits = len(graph.nodes)
        identity = GraphStabilizer(node_indices=set(), string=stim.PauliString(n_qubits))
        rfull: GraphStabilizer = reduce(mul, stabdict.values(), identity)

        # (removing S_v leaves I at v and flips Z count on its neighbours — stays in I/X/Y)
        # Step 3a: for each even-degree node v, R\v = Rfull * S_v
        generators: list[GraphStabilizer] = [rfull * stabdict[v] for v, degree in graph.degree if degree % 2 == 0]

        # Step 3b: one R\(u,w) generator per odd-degree node pair
        generators.extend(self.odd_pair_generator(graph, stabdict, rfull))

        # Step 4: create tests — each generator's node_indices form one multi-qubit trap
        tests: list[Test] = [Test(graph=graph, traps=frozenset({frozenset(gs.node_indices)})) for gs in generators]

        return EnumeratedTestSampler(tests)


@dataclass
class FK12V2(VerificationStrategy):
    manual_coloring: Sequence[set[Node]] | None = None

    @override
    def build_sampler(self, graph: Graph) -> EnumeratedTestSampler:
        if self.manual_coloring is None:
            coloring = nx.coloring.greedy_color(graph, strategy="largest_first")
            colors = set(coloring.values())
            nodes_by_color: dict[int, list[int]] = {c: [] for c in colors}
            for node in sorted(graph.nodes):
                color = coloring[node]
                nodes_by_color[color].append(node)
        else:
            # checks that manual_coloring is a proper colouring
            ## first check uniion is the whole graph
            color_union = set().union(*self.manual_coloring)
            if not color_union == set(graph.nodes):
                raise ValueError("The provided colouring does not include all the nodes of the graph.")
            # check that colors are two by two disjoint
            if not disjoint_sets(self.manual_coloring):
                raise ValueError(
                    "The provided colouring is not a proper colouring i.e the same node belongs to at least two colours."
                )

            nodes_by_color = {i: list(c) for i, c in enumerate(self.manual_coloring)}
            colors = set(nodes_by_color.keys())

        # Create the tests : one per color
        tests: list[Test] = [
            Test(graph=graph, traps=frozenset(frozenset([colored_node]) for colored_node in nodes_by_color[color]))
            for color in colors
        ]

        return EnumeratedTestSampler(tests)


@dataclass
class RandomTrapsV2(VerificationStrategy):
    @override
    def build_sampler(self, graph: Graph) -> RandomTestSampler:
        return RandomTestSampler(graph)
