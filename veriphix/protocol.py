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
    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class VerificationProtocol:
    n_comp: int
    n_test: int
    strategy: VerificationStrategy

    def shuffle_rounds(self, rng: Generator | None, *, stacklevel: int = 1) -> list[Round]:
        rng = ensure_rng(rng, stacklevel=stacklevel + 1)
        rounds = [Round.Computation] * self.n_comp + [Round.Test] * self.n_test
        rng.shuffle(rounds)
        return rounds
