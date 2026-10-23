# Regression fixtures

Snapshots of what atomloss computes, written by `tools/make_fixtures.py` and compared by the
`golden` tests in `tests/golden/`. A change of circuit generation, of the loss analysis, of the
reference sampler or of a decoder makes those tests fail. After an intended change, regenerate the
affected sections and review the diff:

```bash
uv run python tools/make_fixtures.py --out tests/fixtures/golden [--sections loss,regen] [--jobs 32]
uv run python tools/make_fixtures.py --out tests/fixtures/golden --check   # exit 1 on any difference
```

The decoders section reads the shots section and needs gurobipy with a license. Output is
deterministic (gzip mtime 0, fixed zip metadata, sorted JSON keys, seeded sampling, Gurobi with
Threads 1): a rerun with the same library versions on the same machine gives identical bytes. A
rerun of a section deletes the files of that section it no longer produces.

Conventions used throughout:

- sha256 values are lowercase hex digests of the UTF-8 text `str(obj)` of a circuit or DEM
  (manifest.json alone hashes file bytes).
- CSR pairs are `<name>_indptr` (int64, `[n_rows + 1]`) and `<name>_indices` (int32); row `i` is
  `indices[indptr[i]:indptr[i + 1]]` (ascending in every table here).
- Packed bit arrays are uint8 `[rows, ceil(S / 8)]` as in `atomloss.loss.ShotBatch`: shot `s` is
  bit `s % 8` of byte `s // 8` (`np.packbits(bits.T, axis=1, bitorder="little")`); padding bits
  are 0.
- `.npz` files load with `np.load(path)` (no pickle); scalars are 0-d arrays.

## manifest.json

`format` (`atomloss.fixtures/1`), `generator`, `atomloss` (package version), `versions` (python
and the libraries), `sections` (present sections), `parameters` (every constant of the tool that
shapes the files: the production config, regen seed and pattern counts, shot cases, decoder
shots, Gurobi settings, tie tolerance, Envelope-Matching weights) and `sha256` (relative path ->
sha256 of the file bytes for every other file below this directory, this README included).

## Noise settings

Absolute rate = multiplier x p (`NoiseRates.scaled(multipliers, p)`). `prod` is the middle sweep
point, the noise multipliers and the seed of the production config (checked by the tool)
`configs/near_threshold/envelope_mle/mid_swap/p0.5_l0.5.toml`.

| setting | p | reset | gate1 | gate2 | measure | idle_pauli | loss | idle_loss | herald_flip |
|---|---|---|---|---|---|---|---|---|---|
| `mix` | 0.01 | 0.7 | 0.3 | 1.1 | 0.9 | 0.4 | 0.25 | 0.15 | 0.2 |
| `pure_loss` | 0.01 | 0 | 0 | 0 | 0 | 0 | 0.25 | 0.15 | 0.2 |
| `no_loss` | 0.01 | 0.7 | 0.3 | 1.1 | 0.9 | 0.4 | 0 | 0 | 0.2 |
| `prod` | 0.02402123320025837 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.25 | 0.25 | 0.25 |

## circuits/ (86 cases)

`circuits/index.json` is a list of:

```json
{"name": "midswap_mem_alt_d3_mix",
 "spec": {"variant": "MIDSWAP", "experiment": "MEMORY", "bases": ["Z"],
          "rounds_per_distance": 3, "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"],
          "cnot_pairs": [[0, 1]], "loss_on_data": true, "loss_on_ancilla": true,
          "exclude_boundary_loss": [], "x_error_instead_of_depolarize": false,
          "noiseless_init": false, "noiseless_final_round": false},
 "d": 3,
 "noise": {"reset": 0.006999999999999999, "gate1": 0.003, ...},
 "noise_multipliers": {"reset": 0.7, ...}, "p": 0.01,
 "file": "circuits/midswap_mem_alt_d3_mix.stim.gz",
 "sha256": "<sha256 of the circuit text>", "dem_sha256": "<sha256 of its DEM text>",
 "num_detectors": 76, "num_observables": 1, "num_qubits": 17}
```

- `spec` holds exactly the `atomloss.circuits.CircuitSpec` fields: enums by member name,
  `cnot_pairs` as a list of pairs (the default `[[0, 1]]` also for experiments that ignore it),
  `exclude_boundary_loss` as a list in `Side` declaration order (UP, DOWN, LEFT, RIGHT). `noise`
  holds exactly the `NoiseRates` fields as absolute probabilities; `noise_multipliers` and `p`
  are the setting they come from.
- `circuits/<name>.stim.gz` is gzip of `str(circuit)` for `build_circuit(spec, d, noise).circuit`
  (all detectors and observables); `sha256` hashes that text.
- Precision: `str(stim.Circuit)` prints instruction arguments with 6 significant digits, so the
  `.stim.gz` text has ROUNDED probabilities. `dem_sha256` is sha256 of
  `str(circuit.detector_error_model())` (stim defaults; DEM text prints full precision). Every
  other section is computed from the full-precision circuit: rebuild circuits from `spec` +
  `noise` when numbers matter.
- Names are `<variant>_<mem|cnot|tele>_<fixed|alt>_d<d>_<noise>[_rm<r>][_<ablation>]`: `fixed`
  is x_order [N0] / z_order [Z0], `alt` is [N0, N3] / [Z0, Z3]; `rm1` means one round per distance
  (default 3); ablations are `no_data_loss`, `no_ancilla_loss`, `excl_<side>`, `x_error`,
  `noiseless_init`, `noiseless_final` and `combo` (exclude UP and LEFT, no ancilla loss, noiseless
  init and final round). TRANSVERSAL_CNOT uses bases [Z, Z] with pairs [(0, 1)], TELEPORTATION
  bases [Z, X, Z] (d cycles).

## loss/ (84 cases: every circuit case with d <= 5 plus `midswap_mem_alt_d7_prod`)

`LossModel.from_circuit(circuit)` tables.

- `loss/<name>.npz`: `loss_prob` (float64 `[L]`, the `I_ERROR[loss]` argument of each loss id in
  flat target order), `num_gates`, `num_measurements`, and CSR pairs `loss_to_gate` (`[L]`
  rows), `gate_to_loss` (`[num_gates]`), `loss_to_measurement` (`[L]`, at most one entry per row),
  `measurement_to_loss` (`[num_measurements]`).
- `loss/<name>.json`: `circuit_without_loss_sha256` (`model.circuit_without_loss`) and
  `pauli_free_sha256` (`model.pauli_free_circuit`).

## regen/ (14 cases)

`regen/<name>.json` is a list of `{"label", "events", "circuit_sha256", "dem_sha256"}`:

- `events`: sorted loss ids. Hand-picked labels: `empty`; `first` ([0]); `last` ([L-1]);
  `shuttle_first` / `shuttle_mid` / `shuttle_last` (the first / middle / last loss id carried by a
  `SWAP[SHUTTLING_SWAP]` before its atom is measured or refilled; absent without shuttling);
  `same_atom` (the first two loss ids live on one atom at once); `dense` (every 17th loss
  id). A hand-picked set equal to an earlier one is omitted (e.g. `shuttle_first` when loss id 0
  is shuttled). Then `random_00..`: the 50 patterns of `draw_patterns(model, 50,
  np.random.default_rng(7), PatternSpec(type=BERNOULLI))` (duplicates kept).
- `circuit_sha256`: `str(circuit_from_loss_events(model, events))`.
- `dem_sha256`: `str(gauge_tolerant_dem(regen))` of that circuit.

## shots/

`ReferenceSampler(circuit, noise.herald_flip).sample(n_patterns, m, seed, return_patterns=True)`
on the full-precision circuit of the case of the same name:

| circuit | n_patterns | m | seed |
|---|---|---|---|
| `midswap_mem_alt_d3_prod` | 10000 | 2 | 50 |
| `swap_mem_alt_d3_prod` | 10000 | 2 | 50 |
| `meteor_mem_fixed_d3_prod` | 10000 | 2 | 50 |
| `midswap_mem_alt_d5_prod` | 2500 | 2 | 50 |
| `midswap_cnot_alt_d3_prod` | 5000 | 2 | 50 |
| `toric_midswap_mem_alt_d4_prod` | 5000 | 2 | 50 |

- `shots/<name>.npz`: the `ShotBatch` fields `det` (`[D, ceil(S/8)]`, S = n_patterns x m), `obs`
  (`[O, ...]`), `herald` (`[M, ...]`, heralded measurements after herald flips),
  `loss_patterns` (`[L, ceil(n_patterns/8)]`, the true loss events of every pattern),
  `n_patterns` and `m`. Shots are replica-major: shot `s = j * n_patterns + i` is replica `j` of
  loss pattern `i`.
- `shots/<name>.json`: `circuit`, `n_patterns`, `m`, `seed`, `sampler`, `p`,
  `noise_multipliers`.

## decoders/

Decoder precomputations and outputs on the first 300 shots of `shots/<case>.npz` (in
the stored order, i.e. replica 0 of the first patterns).

A *problem* is a decoder's view of the unfiltered circuit: `LossProblem.build(bundle, detectors,
observable)`. The `mle` problem holds the filters of Envelope-MLE and Average-MLE, the `matching`
problem those of Naive, Marginal- and Envelope-Matching. Detector ids in every table are ids of
the problem's circuit (stim order of the kept DETECTORs); `meta.json` gives `det_columns`, the
unfiltered ids they come from, and `obs_index`, the row of the unfiltered observables the
decoders predict.

| case | d | `mle` problem | `matching` problem |
|---|---|---|---|
| `midswap_mem_alt_d3_prod` | 3 | dets [], obs "" | dets ["Z_0"], obs "" |
| `swap_mem_alt_d3_prod` | 3 | dets [], obs "" | dets ["Z_0"], obs "" |
| `meteor_mem_fixed_d3_prod` | 3 | dets [], obs "" | dets ["Z_0"], obs "" |
| `midswap_mem_alt_d5_prod` | 5 | dets [], obs "" | dets ["Z_0"], obs "" |
| `toric_midswap_mem_alt_d4_prod` | 4 | dets [], obs "" | dets ["Z_0"], obs "" |
| `midswap_cnot_alt_d3_prod` | 3 | dets [], obs "Z_1" | dets ["Z_1"], obs "Z_1" |

### Hyperedge tables (`<case>/<problem>/<table>.npz`)

All tables share one grouped layout:

- `group` int64 `[G]`: group ids (loss ids or measurement ids), ascending; `group_ptr` int64
  `[G + 1]`: the items of group `g` are `group_ptr[g]:group_ptr[g + 1]`;
- `item_ptr` int64 `[I + 1]`, `dets` int32: the detectors of item `i` are
  `dets[item_ptr[i]:item_ptr[i + 1]]`, ascending and distinct; `obs` uint8 `[I]`: the item flips
  the problem's observable;
- one or more value columns of length `I` (below) and possibly 0-d scalars.

Items keep the order of the producing atomloss function. `meta.json["tables"][path]
["test_subset"]` is a seeded subset of groups for slow per-group tests (null = all groups).

`mle/`:

- `pauli_dem.npz` (one group 0): `LossProblem.loss_free_dem()` in DEM order: `p`, `weight`
  (`ln((1 - p) / p)`, the Pauli weights of both MILP decoders).
- `rows_pauli.npz`, `rows_remove_gates.npz` (groups = reachable loss ids):
  `EventRows.build(problem, envelope)` rows of each event in DEM order; `p`. The remove-gates
  rows are also the per-event DEMs of Average-MLE.
- `patterns_pauli.npz`, `patterns_remove_gates.npz` (groups = measurements):
  `MeasurementPatterns.build(problem, envelope)`: `prob`, `weight`.
- `average_mle_dem.npz` (groups = measurements): `AveragedDems.build(...).measurement_dem(m)`;
  `p`.

`matching/`:

- `base.npz` (one group 0): the decomposed loss-free DEM
  (`SparseDEM.from_stim(problem.matching_dem(), obs_index, decompose=True).merged().sorted()`):
  `weight`, `p`; scalar `avg_weight` = `BaseGraph.from_problem(problem).avg_weight`.
- `rows_pauli.npz`, `rows_remove_gates.npz`: as above, for the matching problem.
- `marginal.npz` (groups = measurements): `marginal_edges(problem)`: `q` and `weight` =
  `ln((1 - q) / q)`.
- `envelope_pauli.npz` (groups = measurements): `envelope_edges(problem, pauli rows)`: `mult`
  (multiplicity) and `time_like` (1 = exactly two detectors with the same integer (x, y)). An
  edge of value `v = w_time` (time-like) or `w_space` adds the weight `v * scale *
  avg_weight`.

### `<case>/outputs.npz`

`obs` uint8 `[N, O]` (unfiltered observables of the N shots), `herald_indptr` / `herald_indices`
(CSR of the heralded measurement ids per shot), `no_candidate` uint8 `[N]` (some heralded
measurement has no candidate loss event). Per decoder label `L` (configs in
`meta.json["decoders"]`):

- `pred__L` uint8: predicted flip of the problem's observable.
- MILP labels only (`envelope_mle_pauli`, `envelope_mle_remove_gates`, `average_mle`; MIPGap 0,
  TimeLimit 600.0 s, Threads 1): every shot's parity MILP (`session.build`) solved with
  `solve_parity_milp`: `obj__L` (exact objective of the rounded incumbent), `bound__L`,
  `grb_status__L` (Gurobi status code, 2 = OPTIMAL), `solcount__L`; and the same MILP with the
  observable appended as one more parity row whose target is the opposite prediction:
  `obj_flip__L` (its optimum; nan without an optimum) and `flip_grb_status__L` (a flipped MILP
  without any solution stops the tool). `obj_flip - obj <= 1e-06` marks a tie: both predictions
  are optimal and either may be returned. Trivial shots (no herald, zero syndrome) are solved too
  (objective 0, prediction 0, as the decoders return without a solve).

Labels: `naive_matching`, `marginal_matching`, `envelope_matching_default` (weights (0.1, 0.5)),
`envelope_matching_alt` ((0.23, 0.61)), `envelope_mle_pauli`, `envelope_mle_remove_gates`,
`average_mle`.

### `<case>/meta.json`

`circuit`, `d`, `shots` (file, first), `problems` (per problem: `detectors`, `observable`,
`num_detectors`, `num_unfiltered_detectors`, `det_columns`, `obs_index`, `num_loss`,
`num_measurements`, `circuit_sha256` (problem circuit text), `circuit_without_loss_sha256`,
`dem_sha256` (`gauge_tolerant_dem` of the loss-free problem circuit)), `decoders` (per label: its
`problem` and `config`, the `DecoderConfig.to_dict()` table), `tables` (groups, items,
test_subset per table) and `stats` (row and pattern histograms, base-graph and edge counts,
average weight, and per-decoder output statistics: errors, Gurobi status histograms, ties,
`min_margin`).
