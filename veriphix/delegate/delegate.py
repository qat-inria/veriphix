"""Delegation of blinded runs from the Client to the Server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, overload

from graphix import DensityMatrixBackend, StatevectorBackend
from graphix.rng import ensure_rng
from graphix.simulator import PatternSimulator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TypeVar

    from graphix import DensityMatrix, NoiseModel, Pattern, Statevector
    from graphix.measurements import Outcome
    from graphix.sim import Backend
    from numpy.random import Generator

    from veriphix.delegate import DelegateMeasureMethod, DelegatePrepareMethod
    from veriphix.verify.protocol import TestOr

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


@dataclass(init=False)
class Runner[StateT]:
    """Executes runnables on the Server.

    Attributes
    ----------
    server_factory : Callable[[], Backend[StateT]]
        Builds the Server's backend. A fresh backend is built for every run.
        If not given, :class:`StatevectorBackend` is used for noiseless runs
        and :class:`DensityMatrixBackend` for noisy ones.
    noise_model : NoiseModel, optional
        Noise model of the simulation.
    """

    server_factory: Callable[[], Backend[StateT]]
    noise_model: NoiseModel | None
    _server: Backend[StateT] | None  # For testing only

    @overload
    def __init__(
        self: Runner[Statevector],
        server_factory: None = None,
        noise_model: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: Runner[DensityMatrix],
        server_factory: None = None,
        *,
        noise_model: NoiseModel,
    ) -> None: ...

    @overload
    def __init__(
        self,
        server_factory: Callable[[], Backend[StateT]],
        noise_model: NoiseModel | None = None,
    ) -> None: ...

    def __init__(
        self,
        server_factory: Callable[[], Backend[StateT]] | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        if server_factory is None:
            default_backend = StatevectorBackend if noise_model is None else DensityMatrixBackend
            server_factory = cast("Callable[[], Backend[StateT]]", default_backend)
        self.server_factory = server_factory
        self.noise_model = noise_model
        self._server = None

    def run(self, runnable: Runnable, rng: Generator | None = None, stacklevel: int = 1) -> RunResult:
        """Execute a runnable on a fresh backend.

        Input nodes are initialized in their states from the preparation bank
        before the public pattern is simulated.

        Parameters
        ----------
        runnable : Runnable
            The run to execute.
        rng : Generator, optional
            Random number generator of the simulation. A fresh one is created if ``None``.
        stacklevel : int, optional
            Stack level for the warning emitted when ``rng`` is ``None``.

        Returns
        -------
        RunResult
            A copy of the decoded outcomes of the measured nodes.
        """
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        self._server = self.restart_server(runnable.public)  # Every run we need a fresh backend

        for input_node in runnable.public.input_nodes:
            # prepare_method.preparation_bank contains all blinded states (input and N commands)
            self._server.add_nodes(nodes=[input_node], data=runnable.prepare_method.preparation_bank[input_node])

        sim = PatternSimulator(
            backend=self._server,
            pattern=runnable.public,
            prepare_method=runnable.prepare_method,
            measure_method=runnable.measure_method,
            noise_model=self.noise_model,
        )
        sim.run(input_state=None, rng=rng, stacklevel=stacklevel + 1)

        return dict(runnable.measure_method.results)  # return fresh copy

    def restart_server(self, pattern: Pattern) -> Backend[StateT]:
        """Return a fresh backend for ``pattern``.

        A :class:`StatevectorBackend` is allocated with the capacity required by ``pattern``.

        Parameters
        ----------
        pattern : Pattern
            The pattern to simulate.

        Returns
        -------
        Backend[StateT]
            The fresh backend.
        """
        if self.server_factory is StatevectorBackend:
            # StatevectorBackend.with_capacity returns a StatevectorBackend[Statevector], which is a Backend[Statevector]
            # However, mypy can't infer that Backend[Statevector] is a subtype of Backend[StateT] because Statevector is not
            # a subtype of StateT (so it wouldn't work even if StateT was covariant).
            return cast("Backend[StateT]", StatevectorBackend.with_capacity(max_qubits=pattern.max_space()))
        return self.server_factory()


def delegate[StateT](
    run_stream: Iterator[TestOr[Runnable]], runner: Runner[StateT], rng: Generator | None = None, stacklevel: int = 1
) -> Iterator[TestOr[RunResult]]:
    """Execute a stream of runnables lazily.

    Parameters
    ----------
    run_stream : Iterator[TestOr[Runnable]]
        The runs to execute. Test runs are paired with their :class:`Test`.
    runner : Runner
        The runner executing each run.
    rng : Generator, optional
        Random number generator shared by the simulations of all runs.
    stacklevel : int, optional
        Stack level for the warning emitted when ``rng`` is ``None``.

    Yields
    ------
    TestOr[RunResult]
        The result of each run, paired with its :class:`Test` for test runs.
    """
    for item in run_stream:
        match item:
            case Runnable():
                yield runner.run(item, rng, stacklevel=stacklevel + 1)
            case run, test:
                yield runner.run(run, rng, stacklevel=stacklevel + 1), test
