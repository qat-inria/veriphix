from collections.abc import Callable, Sequence
from typing import TypeVar

import pytest
from graphix import BasicStates, Command, Pattern, PlanarState, Plane, Statevector
from graphix.measurements import Outcome
from graphix.random_objects import rand_circuit
from graphix.sim import Backend
from numpy.random import PCG64, Generator

from tests.test_client import generate_pattern_og
from tests.test_secrets import ALL_FLAGS
from veriphix import Client, Runner, Secrets
from veriphix.blind import DelegablePattern, SecretFlags
from veriphix.delegate import ComputationMeasurements, delegate

StateT = TypeVar("StateT")


def decode_output(
    node: int, results: dict[int, Outcome], delegable_pattern: DelegablePattern, secrets: Secrets
) -> tuple[int, int]:
    """Compute the ``(Z, X)`` byproduct corrections to apply on an output node.

    On top of the flow-induced byproduct (the sum over the ``z_domain`` /
    ``x_domain`` dependencies), the blinding has to be undone:

    - the ``Z`` correction absorbs the ``a_N`` encryption (the ``X`` Pauli
      propagated from the neighbours' ``a`` secrets through the entangling
      ``CZ``\\ s). Since ``decoding_r = r ^ a_N`` and ``r`` is only applied to
      measurement angles, ``r`` is removed on output nodes;
    - the ``X`` correction absorbs the input node's own ``a`` encryption.
    """
    z_decoding = sum(results[z_dep] for z_dep in delegable_pattern.z_byproducts.get(node, set())) % 2
    z_decoding ^= node in (secrets.decoding_r - secrets.r)
    x_decoding = sum(results[x_dep] for x_dep in delegable_pattern.x_byproducts.get(node, set())) % 2
    x_decoding ^= node in secrets.a
    return z_decoding, x_decoding


def decode_quantum_output[StateT](
    results: dict[int, Outcome],
    delegable_pattern: DelegablePattern,
    secrets: Secrets,
    output_nodes: Sequence[int],
    backend: Backend[StateT],
) -> None:
    """Undo the byproducts and the blinding on the output nodes of ``backend``."""
    for node in output_nodes:
        z_decoding, x_decoding = decode_output(node, results, delegable_pattern, secrets)
        if z_decoding:
            backend.correct_byproduct(Command.Z(node, set()))
        if x_decoding:
            backend.correct_byproduct(Command.X(node, set()))


type PatternGenerator = Callable[[Generator], Pattern]
pattern_generators: list[PatternGenerator] = [
    lambda rng: rand_circuit(2, 1, rng).transpile().pattern,
    lambda rng: rand_circuit(5, 10, rng).transpile().pattern,
    lambda rng: generate_pattern_og(),
]


type InputStateGenerator = Callable[[Pattern, Generator], list[PlanarState]]
input_state_generators: list[InputStateGenerator] = [
    lambda pattern, _: [BasicStates.PLUS] * len(pattern.input_nodes),
    lambda pattern, rng: [
        PlanarState(list(Plane)[rng.integers(len(Plane))], rng.uniform(0, 2)) for _ in pattern.input_nodes
    ],  # Random planar states
]


@pytest.mark.parametrize(
    "flags",
    ALL_FLAGS,
)
@pytest.mark.parametrize("pattern_generator", pattern_generators)
@pytest.mark.parametrize("input_state_generator", input_state_generators, ids=["plus", "random"])
@pytest.mark.parametrize("jumps", range(1, 5))
def test_quantum_output(
    fx_bg: PCG64,
    flags: SecretFlags,
    pattern_generator: PatternGenerator,
    input_state_generator: InputStateGenerator,
    jumps: int,
) -> None:
    """Test that the decoded output state equals the unblinded one, for every combination of secrets and inputs."""
    rng = Generator(fx_bg.jumped(jumps))
    pattern = pattern_generator(rng)
    pattern.standardize()

    input_state = input_state_generator(pattern, rng)
    state_ref = pattern.simulate(input_state=input_state, rng=rng)

    runner: Runner[Statevector] = Runner()
    delegable_pattern = DelegablePattern.from_pattern(pattern)
    client = Client(flags)
    states_mapping = client.generate_computation_states(delegable_pattern.public, input_state)
    computation_plan = ComputationMeasurements(delegable_pattern.measurements)
    runnable = client.build_runnable(delegable_pattern, states_mapping, computation_plan, rng)
    run_result = next(delegate(iter([runnable]), runner, rng))

    assert runner._server is not None
    match run_result:
        case dict():
            decode_quantum_output(
                run_result,
                delegable_pattern,
                runnable.measure_method.secrets,
                pattern.output_nodes,
                runner._server,
            )
        case _:
            pass

    assert runner._server.state.isclose(state_ref)
