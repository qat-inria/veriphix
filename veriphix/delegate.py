from __future__ import annotations

from typing import TYPE_CHECKING

from graphix.simulator import PatternSimulator

from veriphix.client import Runnable

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import TypeVar

    from graphix.measurements import Outcome
    from graphix.noise_models import NoiseModel
    from graphix.sim.base_backend import Backend
    from numpy.random import Generator

    from veriphix.client import TestOr

    _StateT = TypeVar("_StateT")

    type RunResult = dict[int, Outcome]
    type Runner = Callable[[Runnable], RunResult]


def delegate(run_stream: Iterator[TestOr[Runnable]], runner: Runner) -> Iterator[TestOr[RunResult]]:
    for item in run_stream:
        if isinstance(item, Runnable):
            yield runner(item)
        else:
            run, test = item
            yield runner(run), test


def make_runner(
    server: Backend[_StateT],
    noise_model: NoiseModel | None = None,
    rng: Generator | None = None,
    *,
    stacklevel: int = 1,
) -> Runner:
    return lambda run: simulator(run, server, noise_model, rng, stacklevel=stacklevel + 1)


def simulator(
    run: Runnable,
    server: Backend[_StateT],
    noise_model: NoiseModel | None = None,
    rng: Generator | None = None,
    *,
    stacklevel: int = 1,
) -> RunResult:

    for input_node in run.public.input_nodes:
        # prepare_method.preparation_bank contains all blinded states (input and N commands)
        # It's a bit strange to access the blinded input states via the prepare method, since the blinding
        # happens is done by the client. I think the best would be to add a new field to Runnable containing the blinded input states (Client does the blinding, and input states are not in the preparation bank)
        server.add_nodes(nodes=[input_node], data=run.prepare_method.preparation_bank[input_node])

    sim = PatternSimulator(
        backend=server,
        pattern=run.public,
        prepare_method=run.prepare_method,
        measure_method=run.measure_method,
        noise_model=noise_model,
    )
    sim.run(input_state=None, rng=rng, stacklevel=stacklevel + 1)

    return dict(run.measure_method.results)  # return fresh copy
