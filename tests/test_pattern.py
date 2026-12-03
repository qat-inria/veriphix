from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from graphix.command import CommandKind
from graphix.random_objects import rand_circuit
from numpy.random import Generator
from stim import PauliString

from veriphix import BQPComp, ObservableEstimation
from veriphix.pattern import DelegablePattern

if TYPE_CHECKING:
    from graphix import Pattern
    from numpy.random import PCG64


def generate_pattern(rng: Generator) -> Pattern:
    """Pattern of a random two-qubit circuit."""
    return rand_circuit(2, 2, rng).transpile().pattern


class TestDelegablePattern:
    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_public(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that the public pattern hides measurements and corrections and keeps the input and output nodes."""
        rng = Generator(fx_bg.jumped(jumps))
        pattern = generate_pattern(rng)
        public = DelegablePattern.from_pattern(pattern).public
        for cmd in public:
            assert cmd.kind not in {CommandKind.X, CommandKind.Z}
            if cmd.kind == CommandKind.M:
                with pytest.raises(AttributeError):
                    _ = cmd.measurement
        assert public.input_nodes == pattern.input_nodes
        assert public.output_nodes == pattern.output_nodes

    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_client_data(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that measurements and output corrections are those of the standardized pattern."""
        rng = Generator(fx_bg.jumped(jumps))
        pattern = generate_pattern(rng)
        delegable_pattern = DelegablePattern.from_pattern(pattern)
        pattern.standardize()
        assert delegable_pattern.measurements == pattern.measurement_commands()
        x_byproducts = {cmd.node: cmd.domain for cmd in pattern.correction_commands() if cmd.kind == CommandKind.X}
        z_byproducts = {cmd.node: cmd.domain for cmd in pattern.correction_commands() if cmd.kind == CommandKind.Z}
        assert delegable_pattern.x_byproducts == x_byproducts
        assert delegable_pattern.z_byproducts == z_byproducts

    @pytest.mark.parametrize("jumps", range(1, 4))
    def test_preprocessed_pattern(self, fx_bg: PCG64, jumps: int) -> None:
        """Test that measurements and output corrections are those of the standardized pattern."""
        rng = Generator(fx_bg.jumped(jumps))
        pattern = generate_pattern(rng)
        bqp_task = BQPComp(pattern, index=0)
        obs_task = ObservableEstimation(pattern, PauliString("ZZ"), eps=0.1)

        for task in (bqp_task, obs_task):
            # The task stores a pre-processed pattern with no output nodes (all qubits are measured)
            delegable_pattern = DelegablePattern.from_pattern(task.pattern)

            assert task.pattern.output_nodes == delegable_pattern.public.output_nodes == []
            assert delegable_pattern.x_byproducts == delegable_pattern.z_byproducts == {}
