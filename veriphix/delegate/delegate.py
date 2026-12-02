"""Delegation of blinded runs from the Client to the Server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphix.simulator import PatternSimulator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TypeVar

    from graphix import Pattern
    from graphix.measurements import Outcome
    from graphix.noise_models import NoiseModel
    from graphix.sim.base_backend import Backend
    from numpy.random import Generator

    from veriphix.delegate import DelegateMeasureMethod, DelegatePrepareMethod
    from veriphix.protocol import TestOr

    StateT = TypeVar("StateT")

    type RunResult = dict[int, Outcome]


@dataclass(frozen=True)
class Runnable:
    """A blinded run, ready to be delegated to the Server.

    Attributes
    ----------
    public : Pattern
        The public pattern executed by the Server.
    measure_method : DelegateMeasureMethod
        The Client's measure method of the run.
    prepare_method : DelegatePrepareMethod
        The Client's prepare method of the run.
    """

    public: Pattern
    measure_method: DelegateMeasureMethod
    prepare_method: DelegatePrepareMethod


@dataclass
class Runner[StateT]:
    """Executes runnables on the Server.

    Attributes
    ----------
    server_factory : Callable[[], Backend[StateT]]
        Builds the Server's backend. A fresh backend is built for every run.
    noise_model : NoiseModel, optional
        Noise model of the simulation.
    rng : Generator, optional
        Random number generator of the simulation.
    stacklevel : int, optional
        Stack level for the warning emitted when ``rng`` is ``None``.
    """

    server_factory: Callable[[], Backend[StateT]]
    noise_model: NoiseModel | None = None
    rng: Generator | None = None
    stacklevel: int = 1
    _server: Backend[StateT] | None = None  # For testing only

    def run(self, runnable: Runnable) -> RunResult:
        """Execute a runnable on a fresh backend.

        Input nodes are initialized in their states from the preparation bank
        before the public pattern is simulated.

        Parameters
        ----------
        runnable : Runnable
            The run to execute.

        Returns
        -------
        RunResult
            A copy of the decoded outcomes of the measured nodes.
        """
        self._server = self.server_factory()  # Every run we need a fresh backend

        for input_node in runnable.public.input_nodes:
            # prepare_method.preparation_bank contains all blinded states (input and N commands)
            # It's a bit strange to access the blinded input states via the prepare method, since the blinding
            # happens is done by the client. I think the best would be to add a new field to Runnable containing the blinded input states (Client does the blinding, and input states are not in the preparation bank)
            self._server.add_nodes(nodes=[input_node], data=runnable.prepare_method.preparation_bank[input_node])

        sim = PatternSimulator(
            backend=self._server,
            pattern=runnable.public,  # can we pass here a min_space pattern without breaking the protocol?
            prepare_method=runnable.prepare_method,
            measure_method=runnable.measure_method,
            noise_model=self.noise_model,
        )
        sim.run(input_state=None, rng=self.rng, stacklevel=self.stacklevel + 1)

        return dict(runnable.measure_method.results)  # return fresh copy


def delegate(run_stream: Iterator[TestOr[Runnable]], runner: Runner[StateT]) -> Iterator[TestOr[RunResult]]:
    """Execute a stream of runnables lazily.

    Parameters
    ----------
    run_stream : Iterator[TestOr[Runnable]]
        The runs to execute. Test runs are paired with their :class:`Test`.
    runner : Runner
        The runner executing each run.

    Yields
    ------
    TestOr[RunResult]
        The result of each run, paired with its :class:`Test` for test runs.
    """
    for item in run_stream:
        match item:
            case Runnable():
                yield runner.run(item)
            case run, test:
                yield runner.run(run), test
