# Veriphix refactor analysis: `main` vs `refactor-client`

Compared revisions (remote `source`):

| Branch | Commit | Description |
|---|---|---|
| `main` | `93bd8e1` | Merge PR #51 (ruff 0.17.5) |
| `refactor-client` | `281a9cf` | Up docstrings (113 commits ahead of `main`) |

Diff in `veriphix/` and `tests/`: 29 files, +2985 / −1705 lines. The old `blinding.py`, `protocols.py` and `verifying.py` are removed. The new code is in `pattern.py`, `secrets.py`, `task.py`, `delegate/` and `verify/`.

Method: I read the source code of both branches and ran both test suites (main: 35 passed; refactor: 229 passed; graphix 0.4.1, Python 3.13). I also ran targeted experiments and benchmarks, described in each section. The scripts are not committed, but each one is described well enough to reproduce.

---

## Task 1: Current status

### 1.1 Architecture

The refactor splits the old `Client` (which held the pattern, secrets, the protocol, the per-run state and the result analysis) into separate parts. Most of them are immutable:

| Concern | Component | Module |
|---|---|---|
| *What* is computed and how outputs are post-processed | `Task` → `BQPComp`, `ObservableEstimation` | `task.py` |
| *How* the computation is verified | `VerificationProtocol(n_comp, n_test, strategy)`, `VerificationStrategy` → `TestSampler` → `Test` | `verify/` |
| *How* it is blinded | `SecretFlags`, `Secrets` (sampled for each run), `DelegablePattern` (private and public views) | `secrets.py`, `pattern.py` |
| Orchestration | `Client(secret_flags)`: `run_protocol`, `stream_runs`, `build_runnable` | `client.py` |
| *Where* it runs | `Runnable`, `DelegateMeasureMethod`, `DelegatePrepareMethod`, `Runner`, `delegate()` | `delegate/` |
| Result | `ProtocolOutcome` (decoded outcome table, rounds × nodes), `decide`, `extract_*_results` | `verify/protocol.py` |

Design features:
- **Stateless client.** Each round samples fresh `Secrets` inside `build_runnable`. The old version mutated `client.secret_datas` and `client.results` in place.
- **Measurement plans.** One `DelegateMeasureMethod` handles both round types: `ComputationMeasurements` (adaptive, using s/t domains) for computation rounds and `FixedMeasurements(X)` for test rounds. The old code needed two subclasses.
- **Lazy pipeline.** `stream_runs` → `delegate` → table filling all use generators, so the full set of runs is never held in memory.
- **Extension points.** New trap schemes subclass `VerificationStrategy.build_sampler(graph)`. New post-processing subclasses `Task.analyze/aggregate`. Other simulators plug in through `Runner(server_factory, noise_model)`.
- **Public pattern.** The Server receives the standardized, space-optimal pattern with angles and corrections removed (`DelegablePattern.public`).

![architecture](architecture.svg)

### 1.2 Workflow: noiseless BQP delegation

```python
from numpy.random import default_rng
from graphix import Circuit
from veriphix import FK12, BQPComp, Client, Runner, VerificationProtocol

rng = default_rng(42)

circuit = Circuit(2)                                   # (1) circuit -> MBQC pattern (graphix)
circuit.h(0); circuit.cnot(0, 1); circuit.rx(1, 0.5)
pattern = circuit.transpile().pattern

task = BQPComp(pattern, index=0)                       # (2) outputs measured in X, decision bit = output 0
protocol = VerificationProtocol(n_comp=20, n_test=20, strategy=FK12())   # (3)
runner = Runner(rng=rng)                               # (4) noiseless -> StatevectorBackend

outcome = Client().run_protocol(task.pattern, None, protocol, runner, rng)   # (5)

accepted = protocol.decide(outcome, threshold=0.1)     # (6) failed-test fraction <= 0.1
answer = task.aggregate_computation_results(outcome)   # (7) majority vote
# -> outcome.outcome_table.shape == (40, 7), 20 test rows, accepted = True, answer = True
```

Inside step (5):
1. `DelegablePattern.from_pattern` standardizes the pattern and derives `public`, `measurements` and `open_graph`.
2. `strategy.build_sampler(graph)` is called once. For FK12 it colours the graph and enumerates one `Test` per colour.
3. `protocol.shuffle_rounds(rng)` yields a random sequence of `Round.Computation` and `Round.Test`.
4. For each round:
   - `Secrets.sample` draws `r`, `a` and `θ`.
   - The unblinded states are built: the input state and |+⟩ for a computation round, or the stabilizer eigenstates of a sampled `Test` for a test round.
   - The states are blinded (`Z(θ) Zʳ Xᵃ`), and a `Runnable` is formed.
5. `Runner.run` allocates a fresh backend, adds the blinded input qubits and runs graphix's `PatternSimulator`. The measure method sends `(−1)ᵃφ + θ` and decodes each outcome with `r ⊕ a_N`.
6. Each round's decoded outcomes become one row of `ProtocolOutcome.outcome_table`. Test rows are recorded with their `Test`.

Steps (6) and (7) operate on the table only. A trap fails when the parity of its outcomes does not match the sign of the stabilizer.

---

## Task 2: Comparison with `main`

### 2.1 Changes in existing functionality

| # | Behaviour | `main` | `refactor-client` | Impact |
|---|---|---|---|---|
| C1 | Acceptance threshold | `threshold: int`, maximum **number** of failed test rounds | `threshold: float`, maximum **fraction** of failed test rounds | Silent semantic change. Old values such as `threshold=5` now always accept. |
| C2 | `decide` with `n_test = 0` | accept (`0 ≤ threshold`) | `mean([]) = nan` → **reject**, with a `RuntimeWarning` | Edge case |
| C3 | BQP majority tie | accept (`count ≥ ⌈n/2⌉`) | reject (`2·count > n`) | Decision differs when `n_comp` is even |
| C4 | Decision bit | first output via a user `output_predicate(str)` | `BQPComp(index=…)`. Arbitrary predicates need a `Task` subclass. | API change, no loss of expressiveness |
| C5 | Plane validation | non-XY measurements raise `ValueError` | `_check_all_measurements_in_xy` exists but is **never called**. YZ/XZ patterns run silently with incorrect blinding. | Regression (see 2.2) |
| C6 | `MaliciousNoiseModel` | `refresh_randomness` is called before each run, so the attack is drawn per round | never refreshed, so the attack is drawn once per protocol | Regression (see 2.2) |
| C7 | Public pattern | original command order, angles removed | standardized and space-optimal | Fewer qubits alive at once (faster). The Server sees a different but still angle-free structure. |
| C8 | Server backend | the user passes `backend_cls` | `Runner` picks a default (statevector without noise, density matrix with noise) and preallocates statevector capacity | Usability |
| C9 | Public API | `Secrets` (flags), `SecretDatas`, `TrappifiedSchemeParameters`, `protocols.FK12(manual_colouring)`, `TestRun` | `SecretFlags`, `Secrets` (values), `VerificationProtocol`, `verify.FK12(manual_coloring)`, `Test` | Breaking. `Secrets` now means something different. |

Blinding and decoding are unchanged: `a` on inputs only, `θ` on measured nodes, decode with `r ⊕ a_N`, and angle `(−1)ᵃφ + θ`. Trap evaluation (parity XOR stabilizer sign) and FK12/Dummyless test generation are also unchanged.

I also checked correctness directly (not covered by the new suite). On 20 random 3-qubit circuits of depth 8, with random XY-plane input states and all secrets on, the decoded quantum output (using the test helper `decode_quantum_output`) matched direct simulation in **20/20** cases.

### 2.2 Lost functionality and regressions

1. **Quantum-output delegation.** `classical_output=False`, `Client.decode_output_state` and `QuantumComputationResult` were removed. Output decoding now exists only as a helper in `tests/test_client.py`. If `run_protocol` receives a pattern with unmeasured outputs, it writes `0` for them, so no quantum output can be produced through the public API.
2. **Plane validation (C5).** Patterns with YZ/XZ measurements are accepted and give wrong results.
3. **Z-basis observable estimation is incorrect under θ-blinding.** This affects new functionality, but it comes from (2). `ObservableEstimation` appends `PauliMeasurement.Z` on outputs, which is an XZ/YZ-plane measurement. `DelegateMeasureMethod` then adds θ to that angle, while the qubit was rotated about Z. The result is a different measurement. Experiment: 1000 computation rounds on a 2-qubit circuit (`ry, cnot, rz, rx`), standard error ≈ 0.03.

   | Observable | Exact | No secrets | θ only | All secrets |
   |---|---|---|---|---|
   | Z⊗I | −0.294 | −0.270 | **−0.002** | **−0.020** |
   | X⊗X | −0.182 | −0.166 | −0.128 | −0.176 |
   | I⊗Y | +0.809 | +0.804 | +0.802 | +0.788 |

   X and Y (XY-plane) estimates are consistent with the exact values. Z estimates collapse to 0 whenever θ is enabled.
4. **Per-round attacks of `MaliciousNoiseModel` (C6).** With `prob=0.5` and 40 test rounds, the failed-test fraction over 6 seeds is `[0.42, 0.45, 0.52, 0.45, 0.57, 0.60]` on `main` and `[0, 0, 1, 1, 0, 0]` on the refactor. The model has become all-or-nothing per protocol.
5. Minor removals:
   - Injection of custom `measure_method_cls` / `test_measure_method_cls`. `build_runnable` hard-codes `DelegateMeasureMethod`.
   - `RandomTraps.create_test_runs` (enumeration).
   - The unused helpers `get_bipartite_coloring` and `get_node_positions`.
   - `ResultAnalysis.quantum_output_states`.
   - `__str__` on run results.

New in the refactor: `ObservableEstimation` (X/Y correct, Z incorrect), per-trap results (`TrapResult`), lazy streaming, pluggable strategies and samplers, and a default backend selection.

### 2.3 Tests that are no longer covered

| Old test | Status in the refactor | Risk |
|---|---|---|
| `test_UBQC`: 10 circuits, 2 qubits, depth 15, quantum output, all secrets | Replaced by `test_quantum_output` on depth-1 circuits and a 3-node graph | Deep adaptive circuits (long s/t domains combined with `a`/`θ`) are no longer tested |
| `test_reject_yz_measurement` | Removed; the check is now dead code | This gap is why finding 2.2.3 went undetected |
| `test_graph_clifford_structure` | Removed; `get_graph_clifford_structure` is not tested directly | Low (covered indirectly by trap tests) |
| `test_refresh_computation_states` (correctness after a change in `a`) | Only *freshness* of secrets is tested (`test_build_runnable_fresh_secrets`) | Low |
| `test_noisy[malicious]` with per-round refresh | Still present, but `prob=1` hides C6 | Medium |

Tests that are missing in both branches but needed:
- **End-to-end `ObservableEstimation` against an exact expectation value.** Only synthetic tables are tested now. Such a test would have caught 2.2.3.
- **Input states other than |+⟩** in delegated runs. Every test uses `BasicStates.PLUS`. Since `X|+⟩ = |+⟩`, the `a`-encryption of the input state is never exercised; only the compensation by angle sign and `a_N` is.
- **Soundness:** a deviating server with `prob < 1`, checking that the failure rate of test rounds scales as expected. `test_noise_models` still says *"For now this fails"* although it passes.
- **Edge cases:** `decide` with `n_test=0`, ties in `BQPComp`, and node labels that are not contiguous (see 3.1).

### 2.4 Performance

Noiseless runs: 20 computation and 20 test rounds, all secrets, statevector backend. Patterns are `rand_circuit(nq, depth).transpile()`. Times are wall-clock medians of 3 runs (1 run for 1079 nodes), measured sequentially on the same machine.

| Nodes (nq × depth) | Strategy | `main` [s] | `refactor-client` [s] | Speed-up |
|---|---|---|---|---|
| 84 (4×6) | FK12 | 0.32 | 0.13 | 2.5× |
| 178 (6×10) | FK12 | 1.73 | 0.32 | 5.4× |
| 440 (8×20) | FK12 | 16.98 | 2.19 | 7.8× |
| 1079 (10×40) | FK12 | 207.0 | 15.7 | 13× |
| 84 (4×6) | Dummyless | 0.54 | 0.26 | 2.1× |
| 178 (6×10) | Dummyless | 3.20 | 0.57 | 5.6× |
| 440 (8×20) | Dummyless | 32.97 | 3.23 | 10× |
| 1079 (10×40) | Dummyless | 415.9 | 22.5 | 18× |
| 36 (3×3), noisy, density matrix, 20 rounds | FK12 | 0.76 | 0.76 | 1.0× |
| 56 (4×4), noisy, density matrix, 20 rounds | FK12 | 1.33 | 1.30 | 1.0× |

Noisy rows use 5 repetitions and `DepolarisingNoiseModel(x_error_prob=0.01)`. Their cost is dominated by density-matrix simulation, which is identical in both branches.

There is **no performance regression**. The refactor is faster in every case.

Why it is faster:
- The test sampler is built once per protocol. `main` re-ran `create_test_runs` for every test round, which meant colouring the graph and building every `TestRun` with its stabilizer each time (all Dummyless generators, in the Dummyless case).
- The space-optimal public pattern and `StatevectorBackend.with_capacity` reduce state-vector work.
- Blinding uses `Statevector.evolve_single` instead of creating a single-qubit backend for each qubit.

Remaining scaling hotspot: stabilizer construction. This logic was inherited from `main`, but it now dominates the runtime at large sizes.
- `build_stabilizer` rebuilds the graph `stim.Tableau` on every call, and it calls `clifford_structure.inverse()` **once for each trap** inside the list comprehension. `merge` is then a Python loop of cost O(n · |traps|).
- FK12 at 1079 nodes has 3 colours with 476, 484 and 119 single-qubit traps. Building their 3 stabilizers takes 10.3 s, which is about 65 % of the 15.7 s total.
- Dummyless calls `build_stabilizer` once per node in `build_sampler`: 0.17 s at 178 nodes, 1.6 s at 440 and 20.8 s at 1079 (roughly cubic).

Computing the inverse tableau once per graph would remove most of this cost. Under `X` measurement, the conjugated single-node stabilizer has the closed form `X_v ∏_{u∈N(v)} Z_u`, so no tableau is needed at all.

---

## Task 3: Evaluation

### 3.1 Rough edges

1. **Implicit coupling between `Task` and `Client`.** The user has to pass `task.pattern`, not `pattern`, to `run_protocol`. Passing the original pattern raises no error: output columns are filled with `0`, so `BQPComp` returns `False`. A signature such as `run_protocol(task, …)` would remove this failure mode.
2. **Only XY-plane measurements are blinded correctly**, but neither `Task` nor `Client` enforces it (2.2.2, 2.2.3). Either restore the validation, or compile Z/YZ measurements into XY measurements with extra nodes.
3. **Unclear basis support.** `FixedMeasurements` and `build_stabilizer` accept any `Axis`, while `Test.__post_init__` rejects anything other than X.
4. **Node labels must be `0…n−1`.**
   - `build_stabilizer` and `generate_test_states` index `stim.PauliString` by node label.
   - A graph labelled `{10, 11, 12}` raises `IndexError: pauli_string.num_qubits != tableau.num_qubits`.
   - This already happened on `main` (`IndexError`), so it is not a regression. It still blocks relabelled or composed patterns.
5. **`decide` semantics:** returns `nan` (and rejects) with no tests, and the threshold is a fraction while `main` used a count (C1, C2).
6. **`Runner` mixes configuration and state:**
   - It is a mutable dataclass with a test-only `_server` field.
   - It stores `stacklevel`.
   - One `rng` is shared across runs, which makes reproducible parallel execution harder.
7. **Small leftovers:**
   - The stale comment `# Add support for input_state = None` in `stream_runs`.
   - A redundant `np.array(...).astype` on the outcome table.
   - `ObservableEstimation.eps` and the `Observable` type are placeholders.
   - `FK12.manual_coloring: Sequence[set]` makes the frozen dataclass unhashable.
   - The stale comment in `test_noise_models`.

### 3.2 Limitations for future extensions

1. **Classical outputs only.** `ProtocolOutcome` is a boolean table and `Task` works on bits, so quantum-output protocols (state delivery, quantum-output verification) cannot be expressed without a second result channel.
2. **One pattern for each protocol, with no adaptivity.**
   - All computation rounds share one pattern and one input state.
   - The round order is fixed before execution, and `decide` runs only after all rounds.
   - This rules out protocols that change the computation per round (parameter sweeps, redundancy across different encodings), abort early, or pick tests based on earlier outcomes.
3. **Trap model.** Traps are restricted to X-basis graph-state stabilizers with one shared measurement basis per `Test`. Dummy-qubit traps (the original FK12 construction), mixed-basis traps and traps on non-graph resource states would require generalizing `Test`.
4. **Server abstraction.**
   - `Runner` is a concrete class tied to graphix's `PatternSimulator`, and deviations are modelled only through a `NoiseModel` fixed for the whole protocol.
   - Real hardware, remote servers, or adversaries that depend on the blinded angles or the round would need an abstract `Runner` / server protocol and a per-run hook (which would also fix C6).
5. **Statistics.** `decide` is a fixed-threshold test. Soundness and completeness bounds (as functions of `n_test`, the number of colours and the noise rate) and confidence intervals for `ObservableEstimation` are not modelled.
6. **Scale.**
   - Dummyless setup grows super-linearly (2.4).
   - The outcome table is dense over all nodes, while only outputs and traps are needed.
   - `delegate` runs sequentially. Streaming makes batching or multiprocessing easy to add, provided RNGs are spawned per run (e.g. `SeedSequence.spawn`).

### 3.3 Summary

The refactor separates the concerns cleanly, makes the client stateless, reproduces the old blinding and trap logic, and is 2–18× faster in noiseless simulation (no change in noisy simulation). Its main defects:
- **Quantum-output support has been lost.**
- **The XY-plane check is silently gone**, which makes Z-basis `ObservableEstimation` return wrong values.
- **Per-round malicious noise has been lost.**
- **The threshold and tie semantics have changed.**

All of these could have been caught by tests that existed on `main` or by simple end-to-end checks.
