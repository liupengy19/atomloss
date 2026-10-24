# Architecture

This page explains how atomloss is organised and how data moves through a run, from a config file
to a figure. The details live in the module docstrings.

## Package map

| Package | Imports | Role | Main modules |
|---|---|---|---|
| `atomloss.config` | stdlib | `atomloss/1` schema as frozen dataclasses, strict loader, hashes, point expansion, `atomloss.spec/1` campaign generator | `schema`, `decoders`, `enums`, `loader`, `hashing`, `expand`, `spec` |
| `atomloss.circuits` | stim | surface-code loss circuits: patch layout, CNOT orders, variants as data, logical experiments, physical schedule, noise and loss emitter, detector/observable tags, viewers | `build`, `bundle`, `layout`, `orders`, `variants`, `experiments`, `schedule`, `emit`, `tags`, `visualize` |
| `atomloss.loss` | numpy, stim; numba in `frames` (opt-in) | loss model tables (CSR), exact per-pattern regeneration, the fast sampler, the reference sampler (tests), `ShotBatch`; the numba frame samplers (benchmarks and tests) | `model`, `regen`, `sampler`, `reference`, `batch`, `patterns`, `frames` |
| `atomloss.decoders` | scipy, pymatching, gurobipy (lazily) | the five decoders, their shared DEM / envelope-row / pattern builders, the Gurobi backend, the preparation cache, weight tuning | `problem`, `dem`, `rows`, `patterns`, `gurobi`, `envelope_mle`, `average_mle`, `envelope_matching`, `marginal_matching`, `naive_matching`, `cache`, `registry`, `tune`, `base` |
| `atomloss.sim` | numpy, stim | seeds, loop plan and stopping rule, scheduler and fork pool, worker, watchdog, batch planning, cost estimates | `seeds`, `plan`, `engine`, `pool`, `worker`, `watchdog`, `tasks`, `shots`, `batch`, `estimate`, `progress` |
| `atomloss.results` | stdlib (numpy on use) | `atomloss.result/1` schema, estimators, atomic I/O, resume ledger, merge, provenance | `schema`, `stats`, `io`, `ledger`, `merge`, `provenance` |
| `atomloss.analysis` | numpy, scipy | tidy dataset over result files, per-round rates, fits, effective distance, thresholds, distance scaling, comparisons, timeouts, tables | `dataset`, `per_round`, `fits`, `effective_distance`, `threshold`, `distance_scaling`, `compare`, `timeouts`, `table` |
| `atomloss.plotting` | matplotlib (lazily) | paper names, colours and markers; opt-in paper style; figure functions | `names`, `style`, `rates`, `threshold`, `distance`, `compare`, `cube`, `common` |
| `atomloss.cli` | stdlib at import | one module per command (`add_parser`, `run`); heavy imports happen inside `run` | `__init__` (registry), `run`, `batch`, ... |
| `atomloss.util` | stdlib | atomic file writes | `atomic` |

The light packages (`config`, `results`, the CLI top level) never import numpy-heavy or
solver code at module level. A ruff rule (TID253) bans module-level imports of matplotlib,
gurobipy, pymatching and scipy.optimize outside `decoders/`, `analysis/` and `plotting/`, and of
numba outside `loss/frames/`. So loading a config never needs a Gurobi license, `atomloss --help`
takes about 0.1 s, and neither `atomloss.loss` nor the engine loads numba.

## Data flow

```text
config.toml ──load_config──▶ Config ──points()──▶ Point(d, p, p_index, absolute NoiseRates)
                               │
                 circuit_spec()│ + Point.noise
                               ▼
                         build_circuit ──▶ CircuitBundle (stim circuit with I_ERROR[loss],
                               │            R[REFILL], SWAP[SHUTTLING_SWAP], tags)
              ┌────────────────┴──────────────────┐
              ▼                                   ▼
  LossSampler(circuit, herald_flip)     LossProblem.build(bundle, detectors, observable)
  .sample(n, m, block_seed(...))                   │  per decoder filter
              │                         prepare_decoder(problem, cfg)   (parent process)
              ▼                                   │  PreparedDecoder: arrays only, picklable
          ShotBatch ─────────────────▶ .open() ──▶ DecoderSession.decode(batch)  (worker)
  (packed det, obs, herald;                        │
   m shots per pattern)                            ▼
                                       DecodeResult(pred, status, seconds)
                                                   │  failed = pred != obs
                                                   ▼
  engine: tasks → ledger records → complete blocks → DecoderStats / PairStats per point
                                                   │  stopping rule at loop boundaries
                                                   ▼
                                ResultFile (atomloss.result/1, atomic JSON)
                                                   │
                     atomloss.analysis.load_results ▼
                    Dataset → per-round rates, fits, thresholds → atomloss.plotting → figures
```

The same chain runs in a few lines of Python, in memory, for one block of one point:

<!-- runnable -->
```python
from atomloss.circuits import build_circuit
from atomloss.config import load_config
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss import LossModel, LossSampler
from atomloss.results import DecoderStats
from atomloss.sim.seeds import block_seed

cfg = load_config("configs/examples/quick.toml")
point = cfg.points()[1]  # d = 3, p = 0.01, with absolute noise rates
bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
model = LossModel.from_circuit(bundle.circuit)
print(f"{bundle.rounds} rounds, {bundle.circuit.num_detectors} detectors, "
      f"{model.num_loss} loss events, {model.num_measurements} measurements")

# Block 0 of loop 0 of this point: 1024 loss patterns with one shot each.
seed = block_seed(cfg.sampling.seed, point.d, point.p, loop=0, block=0)
batch = LossSampler(bundle.circuit, point.noise.herald_flip).sample(1024, 1, seed)

decoder = cfg.decoders["naive"]
problem = LossProblem.build(bundle, decoder.detectors, decoder.observable)
session = prepare_decoder(problem, decoder).open()
result = session.decode(batch)
session.close()

failed = result.pred != batch.obs_bool()[:, problem.obs_index]
stats = DecoderStats(m=batch.m)
stats.add_chunk(batch.errors_per_pattern(failed), result.status, result.seconds)
print(f"{stats.errors}/{stats.shots} failed: LER {stats.ler:.4f} +- {stats.ler_se:.4f}, "
      f"95 % CI {stats.ci95[0]:.4f}..{stats.ci95[1]:.4f}")
```

The engine does exactly this: it adds the ledger, the stopping rule, many blocks, many points, and
a pool of workers.

## Circuits

`build_circuit(spec, d, noise)` takes a `CircuitSpec` (code and circuit-level ablations), a
distance and absolute noise rates, and returns a `CircuitBundle`. The bundle holds the stim
circuit, its round count, the comma-split tag of every detector, the tag of every observable and
filter helpers. The pipeline is:

1. The **experiment** registry (`experiments.py`) turns the spec into a list of logical
   operations: init, rounds, transversal CNOTs and measurements. MEMORY and TRANSVERSAL_CNOT
   measure every patch in its initial basis. TELEPORTATION is its own plan of d cycles.
2. **Observable back-propagation** (`tags.py`) tags each detector with the observables whose
   support it watches (`"Z_0"`, `"Z_0,Z_1"`, ...). Decoders filter on these tags.
3. The **physical schedule** (`schedule.py`) expands each round with one data-driven template.
   The template is parametrised by the variant's lattice, swap layer (none, mid swap after layer 0,
   or end swap in layer 3) and Meteor boundary teleportation (`variants.py`), and by each round's
   CNOT orders.
4. The **emitter** (`emit.py`) writes stim instructions with the noise and loss of the
   [noise model](config-reference.md#noise).

The circuit text is deterministic: qubit numbering and coordinates, instruction order, loss-event
numbering, tags and noise constants depend only on the spec, d and the noise rates. The golden
tests compare circuits, DEMs, loss tables, per-pattern circuits and decoder outputs with stored
regression fixtures, and property tests check every variant and experiment: deterministic
detectors and observables without noise, and the shortest logical error equal to d. Probabilities
in `str(circuit)` keep only 6 digits, so cache keys and anything else that must identify
probabilities use `exact_text(circuit)`. `atomloss circuit` exports a circuit as stim text, as a
Crumble URL or as diagrams, and lists its loss sites.

## Loss model

A loss circuit marks every place an atom can be lost with `I_ERROR[loss](p) q...`. Each target is
one independent loss event, numbered in flat circuit order. A lost atom drops out of every gate
until it is measured (its outcome is then random, and the loss is heralded) or refilled.
`LossModel.from_circuit` analyses a circuit once and stores the incidence tables as CSR arrays:
loss → gates, loss → measurements, measurement → loss events. It also derives the loss-free
circuit and the Pauli-free circuit. `circuit_from_loss_events` regenerates the circuit that one
loss pattern produces, with the lost gates removed and `X_ERROR(0.5)` + `Z_ERROR(0.5)` before the
lost measurements. This exact per-pattern construction is the reference that the fast sampler is
tested against (`ReferenceSampler` samples each pattern's regenerated circuit with stim).

## Fast sampler

Regenerating, compiling and sampling the circuit of every loss pattern (`ReferenceSampler`) costs
several milliseconds per pattern at d = 9. `atomloss.loss.LossSampler` instead runs one
`stim.FlipSimulator` for all shots of a block and keeps the loss state of every qubit as a packed
bit row over shots. The circuit is compiled once into a short step program:

| Step | What it does |
|---|---|
| segment | loss-independent instructions (noise, resets, shuttling swaps), run as one stim circuit on all shots |
| loss | Bernoulli loss draws per pattern (`generate_bernoulli_samples`), tiled to the m shots of each pattern, OR-ed into the loss rows |
| refill | clears the loss rows of refilled qubits |
| shuttle | swaps the loss rows of shuttled atoms (stim swaps their frames) |
| two-qubit gate | applies the gate to every shot, then undoes it in the shots where one of its atoms is lost: the post-gate frame bits are appended to the measurement record (`append_measurement_flips`) and fed back with classically controlled `CX` / `CZ rec[-k]` |
| measurement | randomizes lost measurements (X and Z flips with probability 1/2, injected the same way), sets their herald bits, and clears the loss (implicit refill) |

Detectors and observables are XORs of the real measurement rows, and the heralds are XORed with
Bernoulli(`herald_flip`) flips. To keep stim's measurement record small, the frames move to a
fresh simulator at fixed checkpoints. The output is a `ShotBatch` of packed `det`, `obs` and
`herald` rows in replica-major shot order.

The method is exact in distribution for CSS circuits (R, RX, M, MX, MR, CX, SWAP and Pauli
noise), for which the all-zero record is a valid noiseless run of every gate-deleted circuit. It
rejects anything else. It runs at 70,000 shots/s per core at d = 9 (Mid-SWAP, 27 rounds). The
statistical tests compare it with the exact detector and pairwise rates of the regenerated
circuits' DEMs (with injected sampler faults as negative controls), with the exact joint
distribution of random small CSS circuits, and with the reference sampler.

### Numba frame samplers

`atomloss.loss.frames` holds two more exact samplers with the constructor and `sample` contract
of `LossSampler`: the same `ShotBatch` layout, m replicas per pattern, `forced`,
`return_patterns`, herald flips and `pauli_free`. They are opt-in. They import numba, the engine
does not use them, and importing `atomloss.loss` does not load them. They serve the benchmark
(`tools/bench_sampler.py --sampler masked` or `--sampler port`) and the tests.

- `compile_program` flattens `circuit_without_loss` into int32 op arrays, one op per target or
  pair, and carries over the loss model's tables: loss event → dropped gate *slots* and loss
  event → lost measurement. A gate that no loss event reaches gets no slot and always acts. Every
  shuttling swap is such a gate: the model has already moved the loss of the shuttled atoms.
- `MaskedFrameSampler` runs the Pauli frames of a tile of about 4096 shots through the op program
  at once, 64 shots per machine word. Each gate acts only in the shots where its packed dropped
  bit is 0, a lost measurement gets random X and Z flips first, and noise is sampled by geometric
  skipping. Loss patterns are drawn per pattern and replicated over the m shots of the tile.
- `PortSampler` propagates every random source once through the loss-free circuit: noise
  components, lost-measurement flips, stabilizer gauge bits, and the correction that undoes each
  droppable gate. It keeps sparse maps from each source to the outputs it flips and to the inputs
  ("ports") of later droppable gates. Per shot it adds only the fired sources and then, in time
  order, the corrections of the dropped gates. A shot costs time in proportion to its fired
  sources and dropped gates.

Both report detection events relative to each pattern's own noiseless circuit, as
`circuit_from_loss_events` + stim does. For CSS circuits this equals the loss-free reference.
Circuits with H, S or CZ-type gates get a warning, and deterministic X, Y, Z gates are rejected.
The samplers use their own RNG (xoshiro256** streams from numpy's `SeedSequence`). For a given seed
they equal `LossSampler` in distribution, not bit for bit. The same arguments always give the same
batch, and the two samplers draw the same loss patterns for the same seed. `frames.validation`
checks their models exactly:

- `dem_equivalence_check`: the loss-conditioned error model that the port model implies equals
  `gauge_tolerant_dem` of the regenerated circuit, modulo the gauge span. This pins down the
  port model's sparse maps and the compiled noise probabilities.
- `bitexact_check`: the port evaluation of one shot equals a scalar reference evaluation of the
  masked-frame rules, bit for bit, on the same supplied randomness.

Both checks pass on every golden circuit and on a memory circuit rewritten with H, S and CZ
gates. Neither runs the sampling kernels themselves (geometric skipping, component choice,
lost-measurement and herald flips, tiling). Small circuits with certain outcomes and the
statistical tests cover those. The statistical tests of `LossSampler` (exact DEM rates, the exact
joint distribution of random circuits, the stored reference shots) also run on both samplers,
with negative controls, and so do random circuits with H, S and CZ-type gates and non-uniform
Pauli channels.

Throughput at d = 9 (Mid-SWAP memory, 27 rounds, production noise as in
`tools/bench_sampler.py`, 10,000 patterns with m = 2) was measured side by side on one core of a
loaded machine, where `LossSampler` reached about 49,000 shots/s instead of 70,000:

| Sampler | shots/s | Notes |
|---|---|---|
| `LossSampler` | ~49,000 | |
| `MaskedFrameSampler` | ~105,000 | the first call in a fresh environment compiles the numba kernels (~8 s; cached on disk afterwards) |
| `PortSampler` | ~2,000 | ~0.9 s precompute; 433 dropped gates per shot (~44,000 shots/s with no loss); in a fresh environment the constructor and the first call also compile the numba kernels (~14 s; cached on disk afterwards) |

The masked sampler spends most of its time sampling Pauli noise (about 190 noise events per shot
at d = 9). The port sampler pays off only when few gates are dropped and little noise fires per
shot. Its main use here is as an independent exact cross-check.

numba checks a kernel cached on disk only against the file that defines it, but the cached code
keeps the constants it read and the kernels it calls as they were at compile time. So every
cached kernel, and every op code and helper one reads, lives in `loss/frames/kernels.py`, where
any edit invalidates them all together. Keep new kernels there, or leave them uncached as
`validation.frame_eval` is. To force a fresh compile, run
`find src/atomloss/loss/frames/__pycache__ -name '*.nb[ic]' -delete` (or clear `NUMBA_CACHE_DIR`
when it is set).

## Decoders

Every decoder has the same life cycle:

1. `prepare` builds a picklable `PreparedDecoder` in the parent process.
2. Every worker calls `open()` once, which is where the Gurobi environment is created.
3. The worker calls `decode(batch, shots)` per task and gets one prediction and one status code
   per shot.

`LossProblem` is one decoder's view of the bundle: the circuit filtered to its detectors and
observable, the `LossModel` of that circuit, and the columns of the batch to read.

Shared building blocks:

- **`SparseDEM`**: detector error models as sparse columns (detectors × mechanisms, observable
  bit, probability), built from stim DEMs. A *gauge-tolerant* DEM turns observables into
  detectors and allows gauge detectors, because lost measurements make some detectors random.
- **`EventRows`**: the DEM rows that each reachable loss event's envelope adds.
  - Pauli Envelope: all events in **one** DEM pass. Every insertion is tagged `L{e}`, and stim
    never merges differently-tagged errors. This takes about 5 s at d = 9, where one DEM per
    event would take about 2 core-hours.
  - Remove Gates: one DEM per event, fanned out over a fork pool and stored in the cache.
- **`PrepCache`**: content-addressed `.npz` products under `~/.cache/atomloss/prep/`, keyed on the
  full-precision circuit text and the decoder parameters. Writes are atomic and locked, and the
  archives hold plain arrays, loaded with `allow_pickle=False` ([cache](cli.md#atomloss-cache)).
- **Gurobi backend** (`gurobi.py`, the only module that imports gurobipy): one parity MILP form
  for both MILP decoders, `min c·x + w·y` subject to `A_x x + A_y y − 2k = s` and one-hot groups
  `B y = 1`. It is built with the matrix API in a persistent per-process environment, so the
  setup per shot takes milliseconds. Solver outcomes map to status codes. `TIMEOUT_NO_INCUMBENT`
  and hard timeouts fall back to the Naive Matching prediction. An infeasible model raises
  `MilpInfeasibleError`.

The decoders:

| Decoder | Precomputation (once per point) | Per shot |
|---|---|---|
| Envelope-MLE | loss-free Pauli DEM with weights ln((1−p)/p); envelope rows; per measurement the distinct XOR patterns of its candidate events' rows, weighted −ln(P/ΣP) | parity MILP with one one-hot group per heralded measurement |
| Average-MLE | per event the Remove Gates DEM (keeping the `X_ERROR(0.5)` of lost measurements); per measurement the probability-weighted average over its candidate events; the union edge table | vectorised combination p = (1 − Π(1 − 2pᵢ))/2 of the heralded measurements' mechanisms, then a min-weight MILP |
| Envelope-Matching | loss-free matching graph; per measurement the graph-like envelope edges with their multiplicities, classed time-like or space-like | heralded measurements merge their edges (weight w_time or w_space × scale × mean base weight) into the graph, then PyMatching |
| Marginal-Matching | per measurement the marginal-loss edges from one tagged DEM pass (conditional marginals along the atom's path; only shuttling swaps move a loss, refill ends it) | merge the heralded measurements' edges (independent rule, in log space), then PyMatching; shots with the same heralds share one graph |
| Naive Matching | PyMatching graph of the decomposed loss-free DEM | `decode_batch` |

`atomloss tune` fits Envelope-Matching's (w_time, w_space) by Nelder–Mead on fixed shots from a
reserved seed stream.

## Engine

`atomloss.sim.engine.run_configs` runs any number of configs on one pool. `run_config` is the
one-config case, used by `atomloss run`; `atomloss batch` passes many configs. A run has four
phases:

1. **Open.** Every config opens or resumes its ledger and replays it. Completed tasks refill
   their blocks, and recorded stopping decisions and failures are reapplied.
2. **Prepare.** The parent builds every point's circuit and prepares its decoders, before any
   worker exists. Expensive steps fan out over a temporary fork pool. With many points, whole
   points are prepared in parallel helper processes.
3. **Schedule.** Workers are forked on demand and inherit the prepared state copy-on-write. A
   task is a pattern range of one RNG block of one loop. All matching decoders decode a task
   together; a MILP decoder decodes it alone with a few shots. Task sizes follow the measured
   costs, so a task lasts about `chunk_seconds`, and tasks shrink towards the end of a loop.
   - At most `max_active_points` points are active, and an idle worker activates one more.
   - Points start longest first, by their estimated remaining core-seconds.
   - Workers prefer points and blocks they already hold.
   - A fairness share keeps short configs moving.
4. **Record.** Every completed task is appended to its config's ledger. Complete blocks are added
   to the statistics, complete loops trigger the per-decoder stopping decisions, and result files
   are rewritten atomically.

Data depend only on the configs. Blocks are the RNG unit, loop sizes depend only on the loop
index, and statistics are assembled per block, so worker count, task sizes, point order and
interruptions do not change any count ([reproducibility](results-format.md#reproducibility)).

**Robustness.**

- Each worker writes a heartbeat (task, decoder, shot) to shared memory. The watchdog SIGKILLs a
  worker whose MILP shot exceeds its hard timeout, or whose task far exceeds its expected time,
  respawns it, and resubmits the task with that shot marked `HARD_TIMEOUT`. Gurobi's C code cannot
  be interrupted by a signal alarm.
- Other crashes are retried up to 3 times, then the point is marked failed.
- The first SIGINT stops dispatching and waits for running tasks; the second kills the workers.
  Workers run in their own session, so terminal signals reach only the scheduler.

## Results, analysis and plotting

`atomloss.results` stores sufficient statistics (n, m, E, Q = Σk², timeouts) per decoder and
paired statistics per decoder pair. Estimators, merge and ledger are described in
[results-format.md](results-format.md). `atomloss.analysis.load_results` reads result files
into a `Dataset` without pandas: one record per (file, point, decoder), with config columns and
meta tags. On top of it sit:

- per-round rates with delta-method errors and mapped Wilson intervals;
- effective distances (weighted least squares or a binomial GLM);
- threshold collapse fits with bootstrap intervals, and curve crossings;
- distance scaling Λ;
- paired ratios with McNemar tests;
- timeout bounds.

`atomloss.plotting` draws the paper figures with the object-oriented matplotlib API and fixed
paper names, colours and markers. The scripts in `figures/` combine both for the complete figure
set.
