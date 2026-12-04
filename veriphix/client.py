"""Client of a delegated, verifiable MBQC protocol."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
from graphix import Axis, BasicStates, Pauli
from graphix.fundamentals import IXYZ_VALUES

from veriphix.delegate import (
    ComputationMeasurements,
    DelegateMeasureMethod,
    DelegatePrepareMethod,
    FixedMeasurements,
    Runnable,
    Runner,
    delegate,
)
from veriphix.pattern import DelegablePattern
from veriphix.secrets import SecretFlags, Secrets
from veriphix.verify import Round, VerificationProtocol
from veriphix.verify.protocol import ProtocolOutcome

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet
    from typing import TypeVar

    from graphix import Pattern, PlanarState
    from numpy.random import Generator
    from stim import PauliString

    from veriphix.delegate.measure import MeasurementPlan
    from veriphix.pattern import Node
    from veriphix.task import Task
    from veriphix.verify import Test
    from veriphix.verify.protocol import Row, TestOr

    _StateT = TypeVar("_StateT")
    _T = TypeVar("_T", bound=np.generic)
    _R = TypeVar("_R", bound=np.generic)


@dataclass(frozen=True)
class Client:
    """Client of a delegated, verifiable MBQC protocol.

    The Client blinds each run with freshly sampled secrets and interleaves
    computation and test rounds according to a verification protocol.

    Attributes
    ----------
    secret_flags : SecretFlags
        Which blinding secrets are sampled for each run.
    """

    secret_flags: SecretFlags = dataclasses.field(default_factory=SecretFlags)

    def build_runnable(
        self,
        delegable_pattern: DelegablePattern,
        states_mapping: Mapping[Node, PlanarState],
        plan: MeasurementPlan,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> Runnable:
        """Build a blinded run (computation or test) from unblinded states and measurements.

        New secrets are sampled at every call, so that distinct runs are blinded independently.

        Parameters
        ----------
        delegable_pattern : DelegablePattern
            The pattern to run.
        states_mapping : Mapping[Node, PlanarState]
            The unblinded state of every node, including inputs.
        plan : MeasurementPlan
            The unblinded measurements of the run.
        rng : Generator, optional
            Random number generator used to sample the secrets.
        stacklevel : int, optional
            Stack level for the warning emitted when ``rng`` is ``None``.

        Returns
        -------
        Runnable
            The blinded run. Input nodes are not yet added to any backend.
        """
        secrets = Secrets.sample(delegable_pattern.open_graph, self.secret_flags, rng=rng, stacklevel=stacklevel + 1)

        measure_method = DelegateMeasureMethod(secrets, plan)

        # states_mapping maps a blinded state to ALL nodes, inputs and ancillas
        preparation_bank = secrets.blind_state_mapping(states_mapping)
        prepare_method = DelegatePrepareMethod(preparation_bank)

        # At this stage, input nodes have not been addded the backend, but the prepare method has the capability to do so.
        # This is the responsability of the function who runs the protocol
        return Runnable(delegable_pattern.public, measure_method, prepare_method)

    def stream_runs(
        self,
        delegable_pattern: DelegablePattern,
        input_state: Sequence[PlanarState],
        protocol: VerificationProtocol,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> Iterator[TestOr[Runnable]]:
        """Lazily generate the blinded runs of a protocol, in random order.

        Computation rounds run the pattern on ``input_state``. Test rounds prepare
        the eigenstates of the stabilizer of a test sampled from the protocol's
        strategy, measure every node in the measurement basis of the test, and are
        paired with their test.

        Parameters
        ----------
        delegable_pattern : DelegablePattern
            The pattern to run.
        input_state : Sequence[PlanarState]
            The state of each input node in computation rounds.
        protocol : VerificationProtocol
            The number of computation and test rounds, and the test strategy.
        rng : Generator, optional
            Random number generator used for round order, tests and secrets.
        stacklevel : int, optional
            Stack level for the warning emitted when ``rng`` is ``None``.

        Yields
        ------
        TestOr[Runnable]
            A computation run, or a test run paired with its test.
        """
        computation_states_mapping = Client.generate_computation_states(delegable_pattern.public, input_state)
        computation_plan = ComputationMeasurements(delegable_pattern.measurements)
        graph = delegable_pattern.open_graph.graph
        nodes = graph.nodes
        # The measurement basis is hardcoded in this function because current protocols
        # only work if test samples are measured along X (before blinding).
        # strategy.build_sampler supports arbitrary axis, so of protocols are generalized accordingly,
        # measurement_basis should become a parameter of this function.
        measurement_basis = Axis.X
        sampler = protocol.strategy.build_sampler(graph, measurement_basis)

        for r in protocol.shuffle_rounds(rng, stacklevel=stacklevel + 1):
            match r:
                case Round.Computation:
                    yield self.build_runnable(
                        delegable_pattern, computation_states_mapping, computation_plan, rng, stacklevel=stacklevel + 1
                    )
                case Round.Test:
                    test = sampler.sample_test(rng, stacklevel=stacklevel + 1)
                    test_states_mapping = Client.generate_test_states(nodes, test.stabilizer)  # Unblinded states
                    measurement_plan = FixedMeasurements(test.measurement_basis)
                    yield (
                        self.build_runnable(
                            delegable_pattern, test_states_mapping, measurement_plan, rng, stacklevel=stacklevel + 1
                        ),
                        test,
                    )
                case _:
                    assert_never(r)

    def run_protocol(
        self,
        task: Task[_T, _R],
        protocol: VerificationProtocol,
        input_state: Sequence[PlanarState] | None = None,
        runner: Runner[_StateT] | None = None,
        rng: Generator | None = None,
        *,
        stacklevel: int = 1,
    ) -> ProtocolOutcome:
        """Delegate all rounds of a protocol and collect their decoded outcomes.

        Parameters
        ----------
        task : Task
            The task whose pattern is delegated. Every measurement of the
            pattern must be in the ``XY`` plane.
        protocol : VerificationProtocol
            The number of computation and test rounds, and the test strategy.
        input_state : Sequence[PlanarState], optional
            The state of each input node in computation rounds. Defaults to ``|+>`` on every input.
        runner : Runner, optional
            Executes each run on the Server. Defaults to a noiseless statevector
            simulation.
        rng : Generator, optional
            Random number generator used for round order, tests, secrets and
            the simulation of each run.
        stacklevel : int, optional
            Stack level for the warning emitted when ``rng`` is ``None``.

        Returns
        -------
        ProtocolOutcome
            The outcome table, with one row per round and one column per node
            of the task's pattern, and the test of each test row.

        Raises
        ------
        ValueError
            If the number of input states differs from the number of input nodes,
            or if a measurement of the task's pattern is not in the ``XY`` plane.
        """
        pattern = task.pattern
        n_inputs = len(pattern.input_nodes)

        if input_state is None:
            input_state = [BasicStates.PLUS] * n_inputs
        elif len(input_state) != n_inputs:
            raise ValueError(
                f"Number of input states ({len(input_state)}) must be equal to the number of pattern input's ({n_inputs})"
            )

        if runner is None:
            runner = cast("Runner[_StateT]", Runner())

        delegable_pattern = DelegablePattern.from_pattern(pattern)
        run_stream = self.stream_runs(delegable_pattern, input_state, protocol, rng, stacklevel=stacklevel + 1)
        results_stream = delegate(
            run_stream, runner, rng=rng, stacklevel=stacklevel + 1
        )  # This is a lazy iterator Iterator[TestOr[RunResult]]

        sorted_nodes = sorted(pattern.nodes())  # all nodes are measured
        test_rows: dict[Row, Test] = {}

        ncols = len(sorted_nodes)
        nrows = protocol.n_comp + protocol.n_test
        outcome_table = np.empty((nrows, ncols), dtype=np.bool)

        for row, item in enumerate(results_stream):
            match item:
                case dict():  # RunResult -> dict[int, Outcome]
                    result = item
                case result, test:
                    test_rows[row] = test

            for col, node in enumerate(sorted_nodes):
                outcome_table[row, col] = bool(result.get(node, 0))  # If quantum output, store 0

        outcome_table = np.array(outcome_table).astype(np.bool)
        node_col_mapping = {node: idx for idx, node in enumerate(sorted_nodes)}

        return ProtocolOutcome(outcome_table, test_rows, node_col_mapping)

    @staticmethod
    def generate_computation_states(public: Pattern, input_state: Sequence[PlanarState]) -> dict[Node, PlanarState]:
        """Return the unblinded state of each node in a computation round.

        Input nodes are prepared in ``input_state`` and every other node in ``|+>``.
        These states are independent of the secrets, which are applied by
        :meth:`Secrets.blind_state`.

        Parameters
        ----------
        public : Pattern
            The public pattern.
        input_state : Sequence[PlanarState]
            The state of each input node, in the order of ``public.input_nodes``.

        Returns
        -------
        dict[Node, PlanarState]
            The unblinded state of every node.
        """
        states_mapping = dict(zip(public.input_nodes, input_state, strict=True))
        states_mapping.update((node, BasicStates.PLUS) for node in public.nodes() if node not in states_mapping)

        return states_mapping

    @staticmethod
    def generate_test_states(nodes: AbstractSet[int], stabilizer: PauliString) -> dict[Node, PlanarState]:
        """Return the unblinded state of each node in a test round.

        Each node is prepared in the ``+1`` eigenstate of its Pauli in ``stabilizer``.

        Parameters
        ----------
        nodes : AbstractSet[int]
            The nodes of the pattern.
        stabilizer : PauliString
            The stabilizer of the test, indexed by node.

        Returns
        -------
        dict[Node, PlanarState]
            The unblinded state of every node.
        """
        # The stabilizer is indexed by node label (see `build_stabilizer`), not by the iteration order of `nodes`
        return {node: Pauli(IXYZ_VALUES[stabilizer[node]]).eigenstate() for node in nodes}
