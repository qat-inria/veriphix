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
    """A single test in a verification protocol.

    A test specifies which qubits to measure (traps), the entanglement
    graph they belong to, and the measurement basis. The stabilizer
    associated with a test defines the ideal eigenstate that the
    verifier checks against.

    Attributes
    ----------
    graph : Graph
        The entanglement (resource) graph on which the test operates.
    traps : frozenset of Trap
        The set of traps to measure. Each trap is a frozenset of node
        indices representing a (possibly multi-qubit) trap.
    meas_basis : Axis, default=Axis.X
        The measurement basis in which the traps are measured.

    Examples
    --------
    >>> from graphix.fundamentals import Axis
    >>> import networkx as nx
    >>> graph = nx.path_graph(3)
    >>> test = Test(graph=graph, traps=frozenset({frozenset({0, 1})}))
    >>> test.meas_basis
    Axis.X
    """

    graph: Graph
    traps: frozenset[Trap]
    meas_basis: Axis = field(default=Axis.X)

    @cached_property  # It seems that we are calling .stablizer once
    def stabilizer(self) -> PauliString:
        """The stabilizer Pauli string for this test.

        Computes the stabilizer whose +1 eigenstate is the ideal state
        of the graph after measuring the traps in the specified basis.
        The result is conjugated back through the CZ network to yield
        the equivalent stabilizer on the input state.

        Returns
        -------
        PauliString
            The stabilizer before the CZ network, of length equal to
            the number of nodes in the graph.

        Notes
        -----
        This property is cached after first access. The stabilizer is
        computed by measuring each trap in ``meas_basis``, conjugating
        through the inverse of the graph's Clifford structure, and
        merging the resulting Pauli strings.
        """
        return build_stabilizer(self.traps, self.graph, self.meas_basis)


def get_graph_clifford_structure(graph: Graph) -> stim.Tableau:
    """Build the Clifford tableau corresponding to a graph state.

    Constructs the unitary that prepares the graph state by applying
    a CZ gate for each edge in the graph. The resulting tableau maps
    an initial all-|+⟩ state to the graph state.

    Parameters
    ----------
    graph : Graph
        The entanglement graph. Each edge (i, j) contributes a CZ gate
        between qubits i and j.

    Returns
    -------
    stim.Tableau
        The Clifford tableau of the CZ circuit defined by the graph.

    Examples
    --------
    >>> import networkx as nx
    >>> graph = nx.path_graph(2)
    >>> tableau = get_graph_clifford_structure(graph)
    >>> tableau.num_rows()
    2
    """
    circuit = stim.Circuit()
    for edge in graph.edges:
        i, j = edge
        circuit.append_from_stim_program_text(f"CZ {i} {j}")
    return circuit.to_tableau()


def merge(strings: list[PauliString]) -> PauliString:
    """Merge a list of Pauli strings into a single Pauli string.

    Computes the (signed) product of Pauli strings that are compatible,
    i.e. they do not have anticommuting terms on any qubit. This is
    used to combine the stabilizer contributions from multiple traps
    into a single stabilizer.

    Parameters
    ----------
    strings : list of PauliString
        The Pauli strings to merge. All must have the same length.

    Returns
    -------
    PauliString
        The merged Pauli string with accumulated sign.

    Raises
    ------
    ValueError
        If any two Pauli strings have incompatible (ant commuting)
        terms on the same qubit.

    Examples
    --------
    >>> from stim import PauliString
    >>> a = PauliString("XZI")
    >>> b = PauliString("III")
    >>> merge([a, b]).to_pauli_string()
    'XZI'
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
    sets : iterable of set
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
def build_stabilizer(
    traps: frozenset[Trap], graph: Graph, measurement_basis: Axis = Axis.X
) -> PauliString:
    """Generate the stabilizer whose eigenstate to prepare given a trap.

    eg for traps measured in X:
    .. math:: S = U_{CZ}^{-1} XXIXXXI

    Parameters
    ----------
    traps : frozenset of Trap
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
        rng : Generator or None, optional
            Random number generator used to select a test. If ``None``,
            a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        Test
            A test to perform in the verification protocol.
        """
        pass


@dataclass
class EnumeratedTestSampler(TestSampler):
    """A test sampler that holds a pre-computed list of all tests.

    All possible tests are enumerated upfront and stored in memory.
    Sampling is then a uniform random choice from this list. This is
    suitable for strategies where the total number of tests is
    manageable (e.g. :class:`FK12V2`, :class:`DummylessV2`).

    Attributes
    ----------
    tests : Sequence of Test
        The complete list of tests to sample from. Must be non-empty.
    """

    tests: Sequence[Test]

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Randomly sample one of the pre-computed tests.

        Parameters
        ----------
        rng : Generator or None, optional
            Random number generator used to select a test. If ``None``,
            a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        Test
            A randomly selected test from ``self.tests``.

        Raises
        ------
        IndexError
            If ``self.tests`` is empty.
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
    enumeration (e.g. :class:`RandomTrapsV2`).

    Attributes
    ----------
    graph : Graph
        The entanglement graph from which trap nodes are sampled.

    Notes
    -----
    The trap size and composition are both random. A node is included
    in the trap with probability 1/2 independently. If all nodes are
    excluded (empty trap), the sampler retries. The probability of
    needing more than k retries is 2^(-n·k), so retries are
    exponentially unlikely for graphs with multiple nodes.
    """

    graph: Graph

    @override
    def sample_test(self, rng: Generator | None = None, *, stacklevel: int = 1) -> Test:
        """Efficiently sample a random test with a single multi-qubit trap.

        Generates a random non-empty subset of nodes (each node
        included with probability 1/2) and returns a test whose traps
        contain only that subset.

        Parameters
        ----------
        rng : Generator or None, optional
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

        return Test(graph=self.graph, traps=frozenset({random_nodes}))


class GraphStabilizer:
    """A stabilizer associated with a set of nodes in a graph.

    Represents a Pauli stabilizer string along with the set of node
    indices it acts non-trivially on. The symmetric difference of
    node index sets and the product of Pauli strings give the
    composite stabilizer.

    Attributes
    ----------
    node_indices : set of int
        The set of node indices on which this stabilizer acts
        non-trivially (i.e. is not the identity).
    string : PauliString
        The Pauli string representing the stabilizer.

    Examples
    --------
    >>> import stim
    >>> a = GraphStabilizer(node_indices={0, 1}, string=stim.PauliString("XX"))
    >>> b = GraphStabilizer(node_indices={1, 2}, string=stim.PauliString("IXI"))
    >>> c = a * b
    >>> sorted(c.node_indices)
    [0, 2]
    >>> c.string.to_pauli_string()
    'XIX'
    """

    def __init__(self, node_indices: set[int], string: PauliString) -> None:
        """Initialize a GraphStabilizer.

        Parameters
        ----------
        node_indices : set of int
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

        Examples
        --------
        >>> import stim
        >>> a = GraphStabilizer({0, 1}, stim.PauliString("XX"))
        >>> b = GraphStabilizer({1, 2}, stim.PauliString("IXI"))
        >>> (a * b).string.to_pauli_string()
        'XIX'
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
    """Abstract base class for a verification strategy.

    A verification strategy defines how to construct a
    :class:`TestSampler` for a given entanglement graph. The sampler
    in turn produces the individual tests to be performed during
    verification.

    This is the top-level extension point for adding new verification
    protocols: subclass this and implement :meth:`build_sampler`.
    """

    @abstractmethod
    def build_sampler(self, graph: Graph) -> TestSampler:
        """Build a test sampler for the given graph.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.

        Returns
        -------
        TestSampler
            A sampler that produces tests to perform on the graph.
        """
        pass


@dataclass
class DummylessV2(VerificationStrategy):
    """Dummyless verification strategy using graph stabilizer generators.

    Constructs a test for each generator in the stabilizer group
    defined by the graph. The generators come in two families:

    1. For each even-degree node *v*: R\\v = Rfull * S_v, where
       Rfull is the product of all per-node stabilizers and S_v is
       the stabilizer acting only on node *v*.
    2. For each pair of odd-degree nodes (u, w): R\\(u,w) generators
       found via a spanning tree over odd-degree nodes.

    Each generator's support (the set of nodes where it acts
    non-trivially) forms a single multi-qubit trap.

    Attributes
    ----------
    odd_pair_generator : OddPairGeneratorFn, default=odd_pair_generators_bfs
        Function that computes the R\\(u,w) generators for pairs of
        odd-degree nodes. Defaults to the BFS-based implementation.

    References
    ----------
    .. [1] Fitzsimons, J. F., & Kashefi, E. (2017). Unconditionally
        verifiable blind quantum computation. Physical Review A,
        96(1), 012303. https://arxiv.org/abs/1203.5217
    """

    odd_pair_generator: OddPairGeneratorFn = odd_pair_generators_bfs

    @override
    def build_sampler(self, graph: Graph) -> EnumeratedTestSampler:
        """Build a sampler containing all dummyless test generators.

        Constructs the full set of stabilizer generators for the
        given graph and wraps them in an :class:`EnumeratedTestSampler`.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.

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
        tests: list[Test] = [Test(graph=graph, traps=frozenset({frozenset(gs.node_indices)})) for gs in generators]

        return EnumeratedTestSampler(tests)


@dataclass
class FK12V2(VerificationStrategy):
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
    manual_coloring : Sequence of set of Node, or None, optional
        A manual proper colouring to use, bypassing the automatic
        ``networkx`` greedy algorithm. Each element of the sequence is
        a set of node indices sharing the same color. If ``None``
        (default), a greedy colouring is computed automatically.

    Raises
    ------
    ValueError
        If the provided ``manual_coloring`` does not cover all nodes
        of the graph.
    ValueError
        If the provided ``manual_coloring`` is not a proper colouring
        (a node belongs to more than one color).

    Warnings
    --------
    When providing a ``manual_coloring``, make sure that the numbering
    of the nodes in the original pattern/graph and the one in the
    colouring are consistent.

    References
    ----------
    .. [FK12] Fitzsimons, J. F., & Kashefi, E. (2017). Unconditionally
        verifiable blind quantum computation. Physical Review A,
        96(1), 012303. https://arxiv.org/abs/1203.5217

    Examples
    --------
    >>> import networkx as nx
    >>> graph = nx.path_graph(3)
    >>> # Automatic colouring
    >>> strategy = FK12V2()
    >>> sampler = strategy.build_sampler(graph)
    >>> len(sampler.tests)
    2
    """

    manual_coloring: Sequence[set[Node]] | None = None

    @override
    def build_sampler(self, graph: Graph) -> EnumeratedTestSampler:
        """Build a sampler with one test per color in the graph colouring.

        Creates one test for each color class. The trap for a test is
        the set of individual single-qubit traps corresponding to the
        nodes of that color.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.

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
            Test(graph=graph, traps=frozenset(frozenset([colored_node]) for colored_node in nodes_by_color[color]))
            for color in colors
        ]

        return EnumeratedTestSampler(tests)


@dataclass
class RandomTrapsV2(VerificationStrategy):
    """Random trap verification strategy.

    Each test consists of a single random multi-qubit trap, generated
    by independently including each node with probability 1/2. No
    tests are pre-computed; sampling is done on the fly.

    This is a naive strategy useful for benchmarking and testing, but
    not for practical verification (it does not guarantee completeness
    or any specific security parameter).

    Examples
    --------
    >>> import networkx as nx
    >>> graph = nx.path_graph(3)
    >>> strategy = RandomTrapsV2()
    >>> sampler = strategy.build_sampler(graph)
    >>> test = sampler.sample_test()
    >>> len(test.traps)
    1
    """

    @override
    def build_sampler(self, graph: Graph) -> RandomTestSampler:
        """Build a random trap test sampler for the given graph.

        Parameters
        ----------
        graph : Graph
            The entanglement (resource) graph to verify.

        Returns
        -------
        RandomTestSampler
            A sampler that generates random single-trap tests on the
            fly. Each test contains one multi-qubit trap formed by a
            random non-empty subset of graph nodes.
        """
        return RandomTestSampler(graph)
