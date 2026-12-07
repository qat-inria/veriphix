from typing import Protocol

import pytest
from graphix import Circuit, Pattern
from graphix.random_objects import rand_circuit
from numpy.random import PCG64, Generator

SEED = 25


class RandPatternFactory(Protocol):
    """Callable building a random pattern from an rng, parameterized by nqubits and depth."""

    def __call__(self, rng: Generator, nqubits: int = 2, depth: int = 2) -> Pattern: ...


@pytest.fixture
def fx_rng() -> Generator:
    return Generator(PCG64(SEED))


@pytest.fixture
def fx_bg() -> PCG64:
    return PCG64(SEED)


@pytest.fixture
def fx_bell_state_pattern() -> Pattern:
    """Pattern of a two-qubit Bell-state circuit, with two output nodes."""
    circuit = Circuit(2)
    circuit.h(0)
    circuit.cnot(0, 1)
    return circuit.transpile().pattern


@pytest.fixture
def fx_hadamard_pattern() -> Pattern:
    """Pattern of a one-qubit circuit applying a Hadamard."""
    circuit = Circuit(1)
    circuit.h(0)
    return circuit.transpile().pattern


@pytest.fixture
def fx_rand_pattern_factory() -> RandPatternFactory:
    """A factory for patterns transpiled from random circuits, parameterized by nqubits and depth."""

    def factory(rng: Generator, nqubits: int = 2, depth: int = 2) -> Pattern:
        return rand_circuit(nqubits, depth, rng).transpile().pattern

    return factory
