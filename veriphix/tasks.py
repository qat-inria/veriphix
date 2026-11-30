"""
This files contains the abstract classes for defining computational tasks as well as the instances handled by veriphix.
The currently handled tasks are BQP (rVBQC) and Observable Estimation (without PEC mitigation).

"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from stim import PauliString

# python 3.12+ syntax
# TODO update depending on the rest of the library, or mapping if we want nodes or done before.
# eg which : are these numbered by graph nodes or circuit outputs?
type Bitstring = Sequence[bool]
# for nows
type Observable = PauliString

# TODO if some of the methods turn out to be static over all instances, implement the change.


@dataclass
class Task[_T: np.generic, _R: np.generic](ABC):  # noqa: UP049
    """Abstract base class for tasks.
    Only concerns computation rounds.

     Parameters
    ----------
    _T : type
        Type of the output returned by the processing of the measurement outcomes of a single round.
    _R : type
        Type of the result produced by the combination of the results of all computaiton rounds.
    """

    @abstractmethod
    def analyzer(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[_T]:
        """Analyze each computation round"""
        ...

    @abstractmethod
    def aggregator(self, comp_results: npt.NDArray[_T]) -> _R:
        """Aggregate results of all computation rounds"""
        ...


@dataclass
class BQPComp(Task[np.bool, np.bool]):
    """Class for the BQP computation task.
    Its analysis is: from a bitstring take a bit, hence the parameter type bool.
    Its aggragation is: given all these outcomes return the majority vote, a bool, hence the second type instance.
    """

    # TODO add predicate
    # TODO add validation?
    index: int

    @override
    def analyzer(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.bool]:
        """Return the target bit of a given Bitstring.

        Parameters
        ----------
        bs : Bitstring
            input bitstring, contains all outcomes.

        Returns
        -------
        bool
            Target bit.
        """
        return bs[:, self.index]

    @override
    def aggregator(self, comp_results: npt.NDArray[np.bool]) -> np.bool:
        """Return the majority vote of all computation outcomes.

        Parameters
        ----------
        comp_results : Bitstring
            Sequence of all computation outcomes (single bit), follows the ordering of the computation rounds, length is number of computation rounds.

        Note
        ----------
        An equal number of zeros and ones (a tie) returns False.

        """
        return 2 * np.sum(comp_results) > len(comp_results)


@dataclass
class ObservableEstimation(Task[np.int_, np.float64]):
    # TODO: discuss this: do we want the task to carry these fields to allow preprocessing?
    # only works for binary observables
    # is that reequired here? Maybe for a preprocessing phase ie incorporating the observable in the circuit.
    obs: Observable
    # precision of the computation? Is that required? here or later?
    eps: float
    output_nodes: list[int]

    @override
    def analyzer(self, bs: npt.NDArray[np.bool]) -> npt.NDArray[np.int_]:
        """Return the outcome (NOT the eigenvalue) of the observable given a Bitstring.
        The outcome is defined as the XOR of individual measuremeznts.

        Parameters
        ----------
        bs : Bitstring
            input bitstring, contains all outcomes.

        Returns
        -------
        int
            outcome of measuring the observable i.e. int for Pauli strings
        """
        return -2 * (np.sum(bs, axis=1) % 2) + 1

    @override
    def aggregator(self, comp_results: npt.NDArray[np.int_]) -> np.float64:
        """Return the final estimator of the expectation value as the mean of all obtained eigenvalues.

        Parameters
        ----------
        comp_results : Sequence[int]
            Sequence of all computation outcomes (eigenvalues), follows the ordering of the computation rounds, length is number of computation rounds.
        """
        return np.mean(comp_results)
