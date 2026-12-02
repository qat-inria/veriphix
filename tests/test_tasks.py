import pytest

from veriphix.tasks import BQPComp


def test_create_BQP() -> None:
    BQPComp(bit=0)


def test_BQP_analyzer() -> None:
    assert BQPComp(bit=0).analyzer([True, False, False])


@pytest.mark.parametrize(
    ("comp_results", "res"),
    [([True, False, False], False), ([True, True, False], True), ([True, True, False, False], False)],
)
def test_BQP_aggregator(comp_results: list[bool], res: bool) -> None:
    assert BQPComp(bit=0).aggregator(comp_results) is res
