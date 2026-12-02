from __future__ import annotations

import enum
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from graphix.rng import ensure_rng
from veriphix.verify.strategy import FK12, Test

if TYPE_CHECKING:
    from numpy.random import Generator
    from veriphix.verify.strategy import VerificationStrategy


type TestOr[_R] = _R | tuple[_R, Test]


class Round(Enum):
    """Type of round in a verification protocol.

    Each round is either a computation round or a test round.
    """

    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class VerificationProtocol:
    """A verification protocol.

    Specifies the number of computation and test rounds to be
    executed and holds verification strategy to be used.

    Attributes
    ----------
    n_comp : int
        Number of computation rounds.
    n_test : int
        Number of test rounds.
    strategy : VerificationStrategy, default = FK12
        Strategy used to generate tests.
    """

    n_comp: int
    n_test: int
    strategy: VerificationStrategy = field(default_factory=FK12)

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
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        rounds = [Round.Computation] * self.n_comp + [Round.Test] * self.n_test
        rng.shuffle(rounds)
        return rounds
