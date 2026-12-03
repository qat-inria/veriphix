"""Verification strategies and the tests they sample."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from functools import cached_property, reduce
from operator import mul
from typing import TYPE_CHECKING, override

import networkx as nx
import stim
from graphix import Axis
from graphix.rng import ensure_rng
from stim import PauliString, Tableau

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from collections.abc import Set as AbstractSet
    from typing import Literal, TypeVar

    from numpy.random import Generator

    from veriphix.pattern import Node

    _T = TypeVar("_T")
    type Trap = frozenset[Node]
    type Graph = nx.Graph[Node]
    type OddPairGeneratorFn = Callable[
        [Graph, dict[Node, GraphStabilizer], GraphStabilizer],
        list[GraphStabilizer],
    ]


@dataclass(frozen=True)
class Test:
    """A single test in a verification protocol.

    A test specifies which qubits to measure (traps), the resource
    graph they belong to, and the measurement basis in which to
    measure the traps.

    Attributes
    ----------
    graph : Graph
        The resource graph on which the test operates.
    traps : frozenset[Trap]
        The set of traps to measure. Each trap is a set of node
        indices representing a (possibly multi-qubit) trap.
    measurement_basis : Axis
        The measurement basis in which the traps are measured.

    Raises
    ------
    NotImplementedError
        If ``measurement_basis`` is not ``Axis.X``, the only basis
        supported by the current protocols.
    """

    graph: Graph
    traps: frozenset[Trap]
    measurement_basis: Axis

    __test__: bool = False  # Tell pytest that Test is not a test suite

    def __post_init__(self) -> None:
        """Check that the traps are measured in a supported basis."""
        if self.measurement_basis != Axis.X:
            raise NotImplementedError("Current protocols only support tests with X-measured traps.")

    @cached_property  # It seems that we are calling .stablizer once
    def stabilizer(self) -> PauliString:
        """The stabilizer corresponding to this test.

        Computes the stabilizer whose +1 eigenstate is the ideal state
        of the graph after measuring the traps in the specified basis.

        Returns
        -------
        PauliString
            The stabilizer corresponding to the test, of length equal
            to the number of nodes in the graph.
        """
        return build_stabilizer(self.traps, self.graph, self.measurement_basis)


def get_graph_clifford_structure(graph: Graph) -> Tableau:
    """Build the Clifford tableau corresponding to a graph state.

    Parameters
    ----------
    graph : Graph
        The resource graph. Each edge (i, j) contributes a CZ gate
        between qubits i and j.

    Returns
    -------
    Tableau
        The Clifford tableau corresponding to the graph state.
    """
    circuit = stim.Circuit()
    for edge in graph.edges:
        i, j = edge
        circuit.append_from_stim_program_text(f"CZ {i} {j}")
    return circuit.to_tableau()


def merge(strings: list[PauliString]) -> PauliString:
    """Merge a list of Pauli strings into a single Pauli string.

    Computes the (signed) product of Pauli strings that are compatible,
    i.e. they do not have anti-commuting terms on any qubit. This is
    used to combine the stabilizer contributions from multiple traps
    into a single stabilizer.

    Parameters
    ----------
    strings : list[PauliString]
        The Pauli strings to merge. All must have the same length.

    Returns
    -------
    PauliString
        The merged Pauli string with accumulated sign.

    Raises
    ------
    ValueError
        If any two Pauli strings have incompatible (anti-commuting)
        terms on the same qubit.
    """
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
    """Check whether given sets are pairwise disjoint.

    Parameters
    ----------
    sets : Iterable[AbstractSet[_T]]
        The sets to check for pairwise disjointness.

    Returns
    -------
    bool
        True if no element belongs to more than one set, False otherwise.
    """
    seen: set[_T] = set()
    for s in sets:
        if seen & s:
            return False
        seen |= s
    return True


# [MUN] TODO: Check if we can use Graphix PauliString to drop stim dep.
def build_stabilizer(traps: frozenset[Trap], graph: Graph, measurement_basis: Axis = Axis.X) -> PauliString:
    """Generate the stabilizer whose eigenstate to prepare given a trap.

    Parameters
    ----------
    traps : frozenset[Trap]
        Traps to measure.
    graph : Graph
        Resource graph.
    measurement_basis : Axis, default=Axis.X
        Basis in which to measure the traps.

    Returns
    -------
    PauliString
        The stabilizer corresponding to the test, of length equal
        to the number of nodes in the resource graph.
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
    """Abstract base class for a test sampler.

    A test sampler encapsulates the logic for producing tests to
    perform in a verification protocol. Subclasses either enumerate
    all tests upfront (:class:`EnumeratedTestSampler`) or generate
    them on the fly (:class:`RandomTestSampler`).
    """

    @abstractmethod
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Sample a single test to perform.

        Parameters
        ----------
        rng : Generator | None, default=None
            Random number generator used to select a test. If ``None``,
            a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        Test
            A test to perform in the verification protocol.
        """


@dataclass
class EnumeratedTestSampler(TestSampler):
    """A test sampler that holds a pre-computed list of all tests.

    All possible tests are enumerated upfront and stored in memory.
    Sampling is then a uniform random choice from this list. This is
    suitable for strategies where the total number of tests is
    manageable (e.g. :class:`FK12`, :class:`Dummyless`).

    Attributes
    ----------
    tests : Sequence[Test]
        The complete list of tests to sample from. Must be non-empty.
    """

    tests: Sequence[Test]

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Randomly sample one of the pre-computed tests.

        Parameters
        ----------
        rng : Generator | None, default=None
            Random number generator used to select a test. If ``None``,
            a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        Test
            A randomly selected test from ``self.tests``.
        """
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        return self.tests[int(rng.integers(len(self.tests)))]


@dataclass
class RandomTestSampler(TestSampler):
    """A test sampler that generates random traps on the fly.

    Each call to :meth:`sample_test` produces a new random test by
    selecting a non-empty random subset of the graph's nodes as a
    single multi-qubit trap. This avoids pre-computing an exponential
    number of tests and is suitable for protocols with no fixed test
    enumeration (e.g. :class:`RandomTraps`).

    Attributes
    ----------
    graph : Graph
        The entanglement graph from which trap nodes are sampled.
    measurement_basis : Axis
        The basis in which the traps of the sampled tests are measured.
    """

    graph: Graph
    measurement_basis: Axis

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Efficiently sample a random test with a single multi-qubit trap.

        Generates a random non-empty subset of nodes (each node
        included with probability 1/2) and returns a test whose traps
        contain only that subset.

        Parameters
        ----------
        rng : Generator | None, default=None
            Random number generator used to select trap nodes. If
            ``None``, a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        Test
            A test with a single random multi-qubit trap.
        """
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

        return Test(graph=self.graph, traps=frozenset({random_nodes}), measurement_basis=self.measurement_basis)


class GraphStabilizer:
    """A stabilizer associated with a set of nodes in a graph.

    Represents a Pauli stabilizer string along with the set of node
    indices it acts on non-trivially. The symmetric difference of
    node index sets and the product of Pauli strings give the
    composite stabilizer.

    Attributes
    ----------
    node_indices : set[int]
        The set of node indices on which this stabilizer acts
        non-trivially (i.e. is not the identity).
    string : PauliString
        The Pauli string representing the stabilizer.
    """

    def __init__(self, node_indices: set[int], string: PauliString) -> None:
        """Initialize a GraphStabilizer.

        Parameters
        ----------
        node_indices : set[int]
            The set of node indices on which the stabilizer acts
            non-trivially.
        string : PauliString
            The Pauli string representing the stabilizer.
        """
        self.node_indices = node_indices
        self.string = string

    def __mul__(self, other: GraphStabilizer) -> GraphStabilizer:
        """Compute the product of two GraphStabilizers.

        The resulting stabilizer acts on the symmetric difference of
        the two node index sets (nodes where both stabilizers act
        cancel out in terms of non-trivial support), with the Pauli
        string being the element-wise product.

        Parameters
        ----------
        other : GraphStabilizer
            The other stabilizer to multiply with.

        Returns
        -------
        GraphStabilizer
            The product stabilizer.
        """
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
    r"""Find R\(u,w) generators for all pairs of odd-degree nodes using a BFS spanning tree.

    Builds a spanning tree of odd-degree nodes by doing BFS over the whole graph.
    Even-degree nodes are traversed transparently; each time the BFS reaches a new
    odd-degree node w from a current odd-degree source src, the path src→…→w (whose
    interior nodes are all even-degree by BFS construction) defines one generator
    R\(src,w) = Rfull x S_src x … x S_w.

    Produces exactly |odd|-1 generators per connected component, i.e. one per edge of
    the spanning tree of odd-degree nodes. Time complexity: O(|V| + |E|).

    Parameters
    ----------
    graph : Graph
        The resource graph.
    stabdict : dict[int, GraphStabilizer]
        Per-node canonical stabilizers S_v.
    rfull : GraphStabilizer
        Product of all S_v (Rfull).

    Returns
    -------
    list[GraphStabilizer]
        The R\(u,w) generators, one per spanning-tree edge of odd-degree nodes.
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


@dataclass(frozen=True)
class VerificationStrategy(ABC):
    """Abstract base class for a verification strategy.

    A verification strategy defines how to construct a
    :class:`TestSampler` for a given entanglement graph. The sampler
    in turn produces the individual tests to be performed during
    verification.

    This is the top-level extension point for adding new verification
    protocols: subclass this and implement :meth:`build_sampler`.
    """

    @abstractmethod
    def build_sampler(self, graph: Graph, measurement_basis: Axis = Axis.X) -> TestSampler:
        """Build a test sampler for the given graph.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.
        measurement_basis : Axis, default=Axis.X
            The basis in which the traps of the sampled tests are measured.

        Returns
        -------
        TestSampler
            A sampler that produces tests to perform on the graph.
        """


@dataclass(frozen=True)
class Dummyless(VerificationStrategy):
    r"""Dummyless verification strategy using graph stabilizer generators.

    Constructs a test for each generator in the stabilizer group
    defined by the graph. The generators come in two families:

    1. For each even-degree node *v*: R\v = Rfull * S_v, where
       Rfull is the product of all per-node stabilizers and S_v is
       the stabilizer acting only on node *v*.
    2. For each pair of odd-degree nodes (u, w): R\(u,w) generators
       found via a spanning tree over odd-degree nodes.

    Each generator's support (the set of nodes where it acts
    non-trivially) forms a single multi-qubit trap.

    Attributes
    ----------
    odd_pair_generator : OddPairGeneratorFn, default=odd_pair_generators_bfs
        Function that computes the R\(u,w) generators for pairs of
        odd-degree nodes. Defaults to the BFS-based implementation.

    References
    ----------
    .. [1] Fitzsimons, J. F., & Kashefi, E. (2017). Unconditionally
        verifiable blind quantum computation. Physical Review A,
        96(1), 012303. https://arxiv.org/abs/1203.5217
    """

    odd_pair_generator: OddPairGeneratorFn = odd_pair_generators_bfs

    @override
    def build_sampler(self, graph: Graph, measurement_basis: Axis = Axis.X) -> EnumeratedTestSampler:
        """Build a sampler containing all dummyless test generators.

        Constructs the full set of stabilizer generators for the
        given graph and wraps them in an :class:`EnumeratedTestSampler`.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.
        measurement_basis : Axis, default=Axis.X
            The basis in which the traps of the sampled tests are measured.

        Returns
        -------
        EnumeratedTestSampler
            A sampler over all dummyless test generators. Each test
            corresponds to one stabilizer generator, whose non-trivial
            support forms a single multi-qubit trap.
        """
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
        tests: list[Test] = [
            Test(graph=graph, traps=frozenset({frozenset(gs.node_indices)}), measurement_basis=measurement_basis)
            for gs in generators
        ]

        return EnumeratedTestSampler(tests)


@dataclass(frozen=True)
class FK12(VerificationStrategy):
    """Graph colouring verification strategy according to [FK12].

    A test (or "Trappified Canvas") is associated with each color in
    a graph colouring. For a given test, the trap nodes are the nodes
    belonging to the color the test corresponds to. This procedure
    only allows for the definition of single-qubit traps.

    If ``manual_coloring`` is not specified, a colouring is found by
    using ``networkx``'s greedy algorithm with the "largest_first"
    strategy.

    Attributes
    ----------
    manual_coloring : Sequence[set[Node]] | None, default=None
        A manual proper colouring to use, bypassing the automatic
        ``networkx`` greedy algorithm. Each element of the sequence is
        a set of node indices sharing the same color. If ``None``
        (default), a greedy colouring is computed automatically.

    Raises
    ------
    ValueError
        If the provided ``manual_coloring`` does not cover all nodes
        of the graph, or is not a proper colouring (a node belongs to
        more than one color).

    References
    ----------
    .. [FK12] Fitzsimons, J. F., & Kashefi, E. (2017). Unconditionally
        verifiable blind quantum computation. Physical Review A,
        96(1), 012303. https://arxiv.org/abs/1203.5217
    """

    manual_coloring: Sequence[set[Node]] | None = None

    @override
    def build_sampler(self, graph: Graph, measurement_basis: Axis = Axis.X) -> EnumeratedTestSampler:
        """Build a sampler with one test per color in the graph colouring.

        Creates one test for each color class. The trap for a test is
        the set of individual single-qubit traps corresponding to the
        nodes of that color.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.
        measurement_basis : Axis, default=Axis.X
            The basis in which the traps of the sampled tests are measured.

        Returns
        -------
        EnumeratedTestSampler
            A sampler over all color-based tests. Each test contains
            one single-qubit trap per node of the corresponding color.

        Raises
        ------
        ValueError
            If ``manual_coloring`` is provided but does not include
            all nodes of the graph.
        ValueError
            If ``manual_coloring`` is provided but is not a proper
            colouring (a node belongs to more than one color).
        """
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
            Test(
                graph=graph,
                traps=frozenset(frozenset([colored_node]) for colored_node in nodes_by_color[color]),
                measurement_basis=measurement_basis,
            )
            for color in colors
        ]

        return EnumeratedTestSampler(tests)


@dataclass(frozen=True)
class RandomTraps(VerificationStrategy):
    """Random trap verification strategy.

    Each test consists of a single random multi-qubit trap, generated
    by independently including each node with probability 1/2. No
    tests are pre-computed; sampling is done on the fly.

    This is a naive strategy useful for benchmarking and testing, but
    not for practical verification (it does not guarantee completeness
    or any specific security parameter).
    """

    @override
    def build_sampler(self, graph: Graph, measurement_basis: Axis = Axis.X) -> RandomTestSampler:
        """Build a random trap test sampler for the given graph.

        Parameters
        ----------
        graph : Graph
            The resource graph on which to generate random traps.
        measurement_basis : Axis, default=Axis.X
            The basis in which the traps of the sampled tests are measured.

        Returns
        -------
        RandomTestSampler
            A sampler that generates random single-trap tests on the
            fly. Each test contains one multi-qubit trap formed by a
            random non-empty subset of graph nodes.
        """
        return RandomTestSampler(graph, measurement_basis)
