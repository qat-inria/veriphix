# Veriphix refactor analysis: `main` vs `refactor-client`

Compared revisions (remote `source`): `main` at `93bd8e1` and `refactor-client` at `16809a1`. Test suites: `main` 35 passed; `refactor-client` 378 passed (graphix 0.4.1, Python 3.13).

## 1. Architecture

| Concern | Component | Module |
|---|---|---|
| *What* is computed and how outputs are post-processed | `Task` → `BQPComp`, `ObservableEstimation` | `task.py` |
| *How* the computation is verified | `VerificationProtocol(n_comp, n_test, strategy=FK12())`, `VerificationStrategy` → `TestSampler` → `Test` | `verify/` |
| *How* it is blinded | `SecretFlags`, `Secrets` (sampled for each round), `DelegablePattern` (private and public views; XY-plane check) | `secrets.py`, `pattern.py` |
| Orchestration | `Client(secret_flags)`: `run_protocol(task, protocol, input_state=None, runner=None, rng=None)`, `stream_runs`, `build_runnable` | `client.py` |
| *Where* it runs | `Runnable`, `DelegateMeasureMethod`, `DelegatePrepareMethod`, `Runner(server_factory, noise_model)`, `delegate()` | `delegate/` |
| Result | `ProtocolOutcome` (decoded outcome table, rounds × nodes), `decide`, `extract_*_results` | `verify/protocol.py` |

![architecture](architecture.svg)

## 2. Examples

All three examples run on `16809a1`. The output shown in each one's final comment comes from that run.

### 2.1 Noiseless BQP computation

```python
from graphix import Circuit
from numpy.random import default_rng

from veriphix import BQPComp, Client, VerificationProtocol

rng = default_rng(42)

circuit = Circuit(2)
circuit.rz(0, 0.8)
circuit.cnot(0, 1)
circuit.rx(1, 0.5)
pattern = circuit.transpile().pattern  # P(output 0 = 1) = 0.905

task = BQPComp(pattern, index=0)  # outputs measured in X, decision bit = output 0
protocol = VerificationProtocol(n_comp=20, n_test=20)  # FK12 by default

outcome = Client().run_protocol(task, protocol, rng=rng)  # noiseless statevector Runner by default

accepted = protocol.decide(outcome, threshold=0.1)  # fraction of failed test rounds <= 0.1
answer = task.aggregate_computation_results(outcome)  # majority vote
# accepted = True, answer = True
```

What `run_protocol` does:
1. It standardizes the pattern into a `DelegablePattern`, which also checks that every measurement is in the XY plane.
2. It builds the strategy's `TestSampler` once.
3. It shuffles the computation and test rounds.
4. For every round it samples fresh secrets `(r, a, θ)` and blinds the states and angles. A test round also samples a `Test` and prepares its stabilizer eigenstates.
5. It runs each round on a fresh backend and decodes the outcomes into one row of the outcome table.

`decide` uses only the test rows, and `aggregate_computation_results` uses only the computation rows.

### 2.2 Noisy BQP computation

```python
from graphix import DepolarisingNoiseModel

from veriphix import Dummyless, Runner

protocol = VerificationProtocol(n_comp=50, n_test=50, strategy=Dummyless())
noise_model = DepolarisingNoiseModel(measure_error_prob=0.01, entanglement_error_prob=0.01)
runner = Runner(noise_model=noise_model)  # DensityMatrixBackend by default when noisy

outcome = Client().run_protocol(task, protocol, runner=runner, rng=rng)

test_results = protocol.extract_test_results(outcome)  # TestResult.Pass / Fail per test row
failure_rate = sum(test_results.values()) / len(test_results)
accepted = protocol.decide(outcome, threshold=0.2)
answer = task.aggregate_computation_results(outcome)
# failure_rate = 0.10, accepted = True, answer = True
```

Over seeds 1–5, the failure rate ranges from 0.02 to 0.14, and every run gives `accepted = True` and `answer = True`.

### 2.3 Observable estimation

```python
from stim import PauliString

from veriphix import ObservableEstimation

circuit = Circuit(2)
circuit.ry(0, 0.6)
circuit.cnot(0, 1)
circuit.rz(1, 0.3)
pattern = circuit.transpile().pattern

task = ObservableEstimation(pattern, PauliString("XY"), eps=0.05)  # Paulis ordered as pattern.output_nodes
protocol = VerificationProtocol(n_comp=400, n_test=100)

outcome = Client().run_protocol(task, protocol, rng=rng)

accepted = protocol.decide(outcome, threshold=0.0)
estimate = task.aggregate_computation_results(outcome)  # mean of (-1)^parity over computation rounds
# accepted = True, estimate = -0.225 (exact <X⊗Y> = -0.250, std. error ≈ 0.05)
```

Only X and Y observables can be used. An observable containing `Z` gives a YZ-plane output measurement, which `run_protocol` rejects with `ValueError: UBQC only works for measurements in plane XY`. This is a limitation of the new feature, not a regression against `main`.

## 3. Regressions with respect to `main`

| # | Regression | `main` | `refactor-client` (`16809a1`) |
|---|---|---|---|
| R1 | **Quantum-output delegation** | `Client(classical_output=False)` delegates with unmeasured outputs and decodes the output state (`decode_output_state`) | There is no public path. `run_protocol` takes a `Task`, and every `Task` measures all outputs. Output decoding exists only as a helper in `tests/test_quantum_output.py`. |
| R2 | `decide` with `n_test = 0` | accepts (`0 ≤ threshold`) | `mean([]) = nan`, so it **rejects** and emits a `RuntimeWarning` |
| R3 | Meaning of the threshold (silent) | `threshold: int`, the maximum **number** of failed test rounds | `threshold: float`, the maximum **fraction**. Old calls such as `threshold=5` now accept any outcome. |
| R4 | BQP majority tie (silent) | accept (`count ≥ ⌈n/2⌉`) | reject (`2·count > n`). The decision differs when `n_comp` is even. |
| R5 | Custom measurement methods | can be injected with `measure_method_cls` / `test_measure_method_cls` | `build_runnable` hard-codes `DelegateMeasureMethod` |

The two regressions found in `281a9cf` are fixed in `16809a1`, and I re-checked both:
- **XY-plane validation is restored** in `DelegablePattern.__post_init__`, so YZ patterns now raise `ValueError`.
- **`MaliciousNoiseModel` again draws the attack separately for each round.** With `prob=0.5` and 40 test rounds, the failed-test fractions over 6 seeds are `[0.70, 0.42, 0.45, 0.55, 0.48, 0.52]`.
