import pytest
from graphix import Circuit, Pattern
from stim import PauliString

from veriphix.tasks import BQPComp, preprocess_pattern


@pytest.fixture
def test_cases() -> list[Pattern]:
    """ Returns a pair (pattern, expected_output_nodes)
    """

    # TODO refactor circuits (fixture?)
    # tried to yield the pattenrs but somehow iterates over the pattern

    cases = []


    circ = Circuit(1)
    circ.h(0)
    pattern = circ.transpile().pattern
    cases.append(pattern)

    circ = Circuit(2)
    circ.h(0)
    circ.cnot(0,1)
    pattern = circ.transpile().pattern
    cases.append(pattern)

    return cases



def test_create_BQP(test_cases) -> None:
    for p in test_cases:
        BQPComp(index=0, pattern=p)


def test_preproc(test_cases) -> None:
    """Tests that preprocessing removes pattern output nodes but stores them separately for postprocessing"""
    for p in test_cases:
        ps = PauliString("X"*len(p.output_nodes))
        pp, o = preprocess_pattern(p, ps)
        assert pp.output_nodes == []
        assert  o == p.output_nodes


def test_BQP_analyzer(test_cases) -> None:
    assert BQPComp(bit=0).analyzer([True, False, False])


@pytest.mark.parametrize(
    ("comp_results", "res"),
    [([True, False, False], False), ([True, True, False], True), ([True, True, False, False], False)],
)
def test_BQP_aggregator(comp_results: list[bool], res: bool) -> None:
    assert BQPComp(bit=0).aggregator(comp_results) is res
