from __future__ import annotations

import enum
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from graphix.rng import ensure_rng

if TYPE_CHECKING:
    from numpy.random import Generator

    from veriphix.strategies import Data, VerificationStrategy


class Round(Enum):
    Computation = enum.auto()
    Test = enum.auto()


@dataclass(frozen=True)
class VerificationProtocol[Data]:
    n_comp: int
    n_test: int
    strategy: VerificationStrategy[Data]

    @property
    def _rounds(self) -> tuple[Round, ...]:
        return (Round.Computation, ) * self.n_comp + (Round.Test,) * self.n_test

    def shuffle_rounds(self, rng: Generator | None, *, stacklevel: int = 1) -> list[Round]:
        rng = ensure_rng(stacklevel=stacklevel + 1)
        rounds = list(self._rounds)
        rng.shuffle(rounds)
        return rounds
