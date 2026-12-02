from __future__ import annotations

import enum
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from graphix.rng import ensure_rng

from veriphix.strategies import Test

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.strategies import VerificationStrategy


type TestOr[_R] = _R | tuple[_R, Test]


class Round(Enum):
    """Type of round in a verification protocol run.

    Each round is either a computation round or a test round.
    """

    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class VerificationProtocol:
    """A verification protocol.

    Splits a protocol run into computation and test rounds and holds
    the strategy used to generate each test.

    Attributes
    ----------
    n_comp : int
        Number of computation rounds.
    n_test : int
        Number of test rounds.
    strategy : VerificationStrategy
        Strategy used to build the test sampler.
    """

    n_comp: int
    n_test: int
    strategy: VerificationStrategy

    def shuffle_rounds(self, rng: Generator | None, *, stacklevel: int = 1) -> list[Round]:
        """Return the computation and test rounds in random order.

        Parameters
        ----------
        rng : Generator | None
            Random number generator used to shuffle the rounds. If
            ``None``, a default generator is used.
        stacklevel : int, default=1
            Stack level to use when reporting the caller's location.

        Returns
        -------
        list[Round]
            A list of ``n_comp`` computation rounds and ``n_test`` test
            rounds, in random order.
        """
        rng = ensure_rng(stacklevel=stacklevel + 1)
        rounds = [Round.Computation] * self.n_comp + [Round.Test] * self.n_test
        rng.shuffle(rounds)
        return rounds
