"""
This files contains the abstract classes for defining computational tasks as well as the instances handled by veriphix.
The currently handled tasks are BQP (rVBQC) and Observable Estimation (without PEC mitigation).

"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

if TYPE_CHECKING == True:
    from stim import PauliString

# python 3.12+ syntax
# TODO update depending on the rest of the library, or mapping if we want nodes or done before.
# eg which : are these numbered by graph nodes or circuit outputs?
type Bitstring = Sequence[bool]
# for nows
type Observable = PauliString

# TODO if some of the methods turn out to be static over all instances, implement the change.

@dataclass
class Task[_T, _R](ABC):  # noqa: UP049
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
    def analyzer(self, bs: Bitstring) -> _T:
        """Analyze each computation round"""
        ...

    @abstractmethod
    def aggregator(self, agg: Sequence[_T]) -> _R:
        """Aggregate results of all computation rounds"""
        ...

    # TODO for now, all these methods are the same and static.
    # do it now or later?
    @abstractmethod
    def acceptor(self, result: _R) -> bool:
        """Decide whether to accept outcome"""
        ...

@dataclass
class BQPComp(Task[bool, bool]):
    """Class for the BQP computation task.
    Its analysis is: from a bitstring take a bit, hence the parameter type bool.
    Its aggragation is: given all these outcomes return the majority vote, a bool, hence the second type instance.
    """

    # TODO add predicate
    # TODO add validation?
    bit: int

    @override
    def analyzer(self, bs: Bitstring) -> bool:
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
        return bool(bs[self.bit])

    @override
    def aggregator(self, comp_results: Bitstring) -> bool:
        """Return the majority vote of all computation outcomes.

        Parameters
        ----------
        comp_results : Bitstring
            Sequence of all computation outcomes (single bit), follows the ordering of the computation rounds, length is number of computation rounds.

        Note
        ----------
        An equal number of zeros and ones (a tie) returns False.

        """
        return 2 * sum(comp_results) > len(comp_results)

    @override
    def acceptor(self, result: bool) -> bool:
        """No additional accept criterion on computation rounds."""
        return True

@dataclass
class ObservableEstimation(Task[int, float]):

    # TODO: discuss this: do we want the task to carry these fields to allow preprocessing?
    # only works for binary observables
    # is that reequired here? Maybe for a preprocessing phase ie incorporating the observable in the circuit.
    obs: Observable
    # precision of the computation? Is that required? here or later?
    eps: float

    @override
    def analyzer(self, bs: Bitstring) -> int:
        """Return the outcome (NOT the eigenvalue) of the observable given a Bitstring.
        The outcom eis defined as the XOR of individual measuremeznts.

        Parameters
        ----------
        bs : Bitstring
            input bitstring, contains all outcomes.

        Returns
        -------
        int
            outcome of measuring the observable i.e. int for Pauli strings
        """
        return 2 * (sum(bs) % 2) + 1

    @override
    def aggregator(self, comp_results: Sequence[int]) -> float:
        """Return the final estimator of the expectation value as the mean of all obtained eigenvalues.

        Parameters
        ----------
        comp_results : Sequence[int]
            Sequence of all computation outcomes (eigenvalues), follows the ordering of the computation rounds, length is number of computation rounds.
        """
        return sum(comp_results) / len(comp_results)

    @override
    def acceptor(self, result: float) -> bool:
        """No additional accept criterion on computation rounds."""
        return True
