from __future__ import annotations

from typing import TYPE_CHECKING, cast

import networkx as nx
import pytest
from graphix import Pattern
from graphix.command import BaseM, N
from graphix.measurements import Measurement, Outcome
from graphix.sim.statevec import Statevector, StatevectorBackend
from graphix.states import BasicStates, PlanarState
from veriphix.verify.strategy import Test as StrategyTest

from veriphix.delegate import (
    DelegateMeasureMethod,
    DelegatePrepareMethod,
    FixedMeasurements,
    Runnable,
    Runner,
    delegate,
)
from veriphix.secrets import Secrets

if TYPE_CHECKING:
    from graphix.command import CommandType
    from numpy.random import Generator


def generate_runnable(state: PlanarState, quantum_output: bool = False) -> Runnable:
    """Runnable measuring a single input node, prepared in ``state``, in the ``Z`` basis without blinding.

    If ``output_state`` is given, an unmeasured output node prepared in ``output_state`` is added.
    """
    cmds: list[CommandType] = [N(node=1), cast("CommandType", BaseM(node=0))]

    bank = {0: Statevector(data=state, nqubit=1), 1: Statevector(data=state, nqubit=1)}

    if not quantum_output:
        cmds.append(cast("CommandType", BaseM(node=1)))

    secrets = Secrets(r=frozenset(), a=frozenset(), theta={0: 0, 1: 0}, decoding_r=frozenset())
    measure_method = DelegateMeasureMethod(secrets, FixedMeasurements(Measurement.Z))
    return Runnable(Pattern(input_nodes=[0], cmds=cmds), measure_method, DelegatePrepareMethod(bank))


class TestDelegate:
    @pytest.mark.parametrize(("state", "outcome"), [(BasicStates.ZERO, 0), (BasicStates.ONE, 1)])
    def test_run(self, fx_rng: Generator, state: PlanarState, outcome: Outcome) -> None:
        """Test that input nodes are prepared in their state from the preparation bank."""
        assert Runner(StatevectorBackend, rng=fx_rng).run(generate_runnable(state)) == {0: outcome, 1: outcome}

    def test_delegate(self, fx_rng: Generator) -> None:
        """Test that test runs are yielded with their test and computation runs alone."""
        runnable = generate_runnable(BasicStates.ONE)
        test = StrategyTest(graph=nx.Graph(), traps=frozenset())
        results = list(delegate(iter([runnable, (runnable, test)]), Runner(StatevectorBackend, rng=fx_rng)))
        expected_result = {0: 1, 1: 1}
        assert results == [expected_result, (expected_result, test)]

    def test_fresh_backend(self, fx_rng: Generator) -> None:
        """Test that each run starts from a fresh backend, so that only its own output qubits remain."""
        states_and_outcomes = [(BasicStates.ZERO, 0), (BasicStates.ONE, 1)]

        runner = Runner(StatevectorBackend, rng=fx_rng)
        run_stream = iter([generate_runnable(state, True) for state, _ in states_and_outcomes])
        for (state, outcome), result in zip(states_and_outcomes, delegate(run_stream, runner), strict=True):
            assert result == {0: outcome}
            assert runner._server is not None
            assert runner._server.state.isclose(Statevector(data=state, nqubit=1))
