"""Malicious noise model."""

from __future__ import annotations

# override introduced in Python 3.12
from typing import TYPE_CHECKING, override

from graphix import KrausChannel, NoiseModel
from graphix.channels import dephasing_channel
from graphix.command import CommandKind
from graphix.noise_models import ApplyNoise, Noise
from graphix.rng import ensure_rng
from graphix.utils import Probability

if TYPE_CHECKING:
    from collections.abc import Iterable

    from graphix.command import BaseM
    from graphix.measurements import Outcome
    from graphix.noise_models.noise_model import CommandOrNoise
    from numpy.random import Generator


class DephasingNoise(Noise):
    """One-qubit dephasing noise with probabibity ``prob``."""

    prob = Probability()

    def __init__(self, prob: float) -> None:
        """Initialize one-qubit dephasing noise.

        Parameters
        ----------
        prob : float
            Probability parameter of the noise, between 0 and 1.
        """
        self.prob = prob

    @property
    @override
    def nqubits(self) -> int:
        """Return the number of qubits targetted by the noise element."""
        return 1

    @override
    def to_krauschannel(self) -> KrausChannel:
        """Return the Kraus channel describing the noise element."""
        return dephasing_channel(self.prob)


class MaliciousNoiseModel(NoiseModel):
    """Malicious noise model.
    Chooses a subset of nodes, and with probability `prob`, attacks them with a full dephasing noise before measurement.

    :param NoiseModel: Parent abstract class class:`graphix.noise_model.NoiseModel`
    :type NoiseModel: class
    """

    def __init__(self, nodes: Iterable[int], prob: float = 0.0, rng: Generator | None = None) -> None:
        self.prob = prob
        self.nodes: set[int] = set(nodes)
        self.refresh_randomness(rng)

    def refresh_randomness(self, rng: Generator | None = None) -> None:
        rng = ensure_rng(rng)
        # self.node = random.choice(self.nodes)
        # self.target_nodes = random.sample(self.nodes, self.n_targets)
        self.attack = bool(rng.uniform() < self.prob)

    @override
    def transpile(
        self, sequence: Iterable[CommandOrNoise], rng: Generator | None = None, *, stacklevel: int = 1
    ) -> list[CommandOrNoise]:
        """Draw whether the attack takes place, then apply the noise to ``sequence``."""
        # The attack must be drawn independently for every run (i.e. every round
        # of a protocol). The simulator calls `transpile` exactly once at the
        # beginning of each run, with the rng of that run, which makes it the
        # natural place to refresh the attack. Without this, the attack would be
        # drawn only once in `__init__`, and every round of a protocol would be
        # either attacked or not.
        self.refresh_randomness(rng)
        return super().transpile(sequence, rng=rng, stacklevel=stacklevel + 1)

    @override
    def input_nodes(
        self, nodes: Iterable[int], rng: Generator | None = None, *, stacklevel: int = 1
    ) -> list[CommandOrNoise]:
        """Return the noise to apply to input nodes."""
        return []

    @override
    def command(
        self, cmd: CommandOrNoise, rng: Generator | None = None, *, stacklevel: int = 1
    ) -> list[CommandOrNoise]:
        """Return the noise to apply to the command `cmd`."""
        if cmd.kind == CommandKind.M and cmd.node in self.nodes and self.attack:
            return [
                ApplyNoise(DephasingNoise(prob=1), [cmd.node]),
                cmd,
            ]  # noise must precede measurement — dephasing after has no effect on the classical outcome
        else:
            return [cmd]

    @override
    def confuse_result(
        self, cmd: BaseM, result: Outcome, rng: Generator | None = None, *, stacklevel: int = 1
    ) -> Outcome:
        """Assign wrong measurement result cmd = "M"."""
        return result
