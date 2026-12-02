from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from graphix.command import CommandKind
from graphix.random_objects import rand_circuit
from numpy.random import Generator

from veriphix.pattern import DelegatedPattern

if TYPE_CHECKING:
    from graphix import Pattern
    from numpy.random import PCG64


def generate_pattern(fx_bg: PCG64, jumps: int) -> Pattern:
    """Pattern of a random two-qubit circuit."""
    return rand_circuit(2, 2, Generator(fx_bg.jumped(jumps))).transpile().pattern


class TestDelegatedPattern:
    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_public(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that the public pattern hides measurements and corrections and keeps the input and output nodes."""
        pattern = generate_pattern(fx_bg, jumps)
        public = DelegatedPattern.from_pattern(pattern).public
        for cmd in public:
            assert cmd.kind not in {CommandKind.X, CommandKind.Z}
            if cmd.kind == CommandKind.M:
                assert not hasattr(cmd, "measurement")
        assert public.input_nodes == pattern.input_nodes
        assert public.output_nodes == pattern.output_nodes

    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_client_data(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that measurements and output corrections are those of the standardized pattern."""
        pattern = generate_pattern(fx_bg, jumps)
        delegated_pattern = DelegatedPattern.from_pattern(pattern)
        pattern.standardize()
        assert delegated_pattern.measurements == pattern.measurement_commands()
        x_byproducts = {cmd.node: cmd.domain for cmd in pattern.correction_commands() if cmd.kind == CommandKind.X}
        z_byproducts = {cmd.node: cmd.domain for cmd in pattern.correction_commands() if cmd.kind == CommandKind.Z}
        assert delegated_pattern.x_byproducts == x_byproducts
        assert delegated_pattern.z_byproducts == z_byproducts
