from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from graphix.simulator import PatternSimulator

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import TypeVar

    from graphix import Pattern
    from graphix.measurements import Outcome
    from graphix.noise_models import NoiseModel
    from graphix.sim.base_backend import Backend
    from numpy.random import Generator

    from veriphix.client import TestOr
    from veriphix.measure import DelegateMeasureMethod
    from veriphix.prepare import DelegatePrepareMethod

    _StateT = TypeVar("_StateT")

    type RunResult = dict[int, Outcome]


@dataclass(frozen=True)
class Runnable:
    public: Pattern
    measure_method: DelegateMeasureMethod
    prepare_method: DelegatePrepareMethod


@dataclass(frozen=True)
class Runner[_StateT]:
    server: Backend[_StateT]
    noise_model: NoiseModel | None = None
    rng: Generator | None = None
    stacklevel: int = 1

    def run(self, run: Runnable) -> RunResult:
        for input_node in run.public.input_nodes:
            # prepare_method.preparation_bank contains all blinded states (input and N commands)
            # It's a bit strange to access the blinded input states via the prepare method, since the blinding
            # happens is done by the client. I think the best would be to add a new field to Runnable containing the blinded input states (Client does the blinding, and input states are not in the preparation bank)
            self.server.add_nodes(nodes=[input_node], data=run.prepare_method.preparation_bank[input_node])

        sim = PatternSimulator(
            backend=self.server,
            pattern=run.public,
            prepare_method=run.prepare_method,
            measure_method=run.measure_method,
            noise_model=self.noise_model,
        )
        sim.run(input_state=None, rng=self.rng, stacklevel=self.stacklevel + 1)

        return dict(run.measure_method.results)  # return fresh copy

    # Do we have to restart the backend?
    # This is NECESSARY if there are unmeasured nodes (quantum outputs)


def delegate(run_stream: Iterator[TestOr[Runnable]], runner: Runner[_StateT]) -> Iterator[TestOr[RunResult]]:
    for item in run_stream:
        if isinstance(item, Runnable):
            yield runner.run(item)
        else:
            run, test = item
            yield runner.run(run), test
