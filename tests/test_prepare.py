from __future__ import annotations

import pytest
from graphix.command import N
from graphix.sim.statevec import Statevector, StatevectorBackend
from graphix.states import BasicStates, PlanarState

from veriphix.delegate import DelegatePrepareMethod

class TestPrepare:
    @pytest.mark.parameterize("state", [BasicStates.ZERO, BasicStates.MINUS, BasicStates.PLUS_I])
    def test_prepare(self, state: PlanarState) -> None:
        """Test that the node is prepared in its state from the bank and not in the state of the command."""
        bank = {0: Statevector(data=state, nqubit=1)}
        backend = StatevectorBackend()
        DelegatePrepareMethod(bank).prepare(backend, N(node=0, state=BasicStates.PLUS))
        assert backend.state.isclose(bank[0])
