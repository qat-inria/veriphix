from __future__ import annotations

import pytest
from graphix import BasicStates, PlanarState, Statevector, StatevectorBackend
from graphix.command import N

from veriphix.delegate import DelegatePrepareMethod


class TestPrepare:
    @pytest.mark.parametrize("state", [BasicStates.ZERO, BasicStates.MINUS, BasicStates.PLUS_I])
    def test_prepare(self, state: PlanarState) -> None:
        """Test that the node is prepared in its state from the bank and not in the state of the command."""
        bank = {0: Statevector(data=state, nqubit=1)}
        backend = StatevectorBackend()
        DelegatePrepareMethod(bank).prepare(backend, N(node=0, state=BasicStates.PLUS))
        assert backend.state.isclose(bank[0])
