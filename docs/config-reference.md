# Config reference

A atomloss **config** describes one physical setup:

- a surface-code experiment and its noise;
- a sweep of distances and physical error rates;
- how the shots are sampled and when a point is finished;
- one or more decoders.

`atomloss run` turns one config into one result file. The format is TOML with schema `atomloss/1`.
The last part of this page describes the experiment *spec* format `atomloss.spec/1`, from which
`atomloss gen` writes whole campaigns of configs.

Contents:

- [Loading rules](#loading-rules)
- [A minimal config](#a-minimal-config)
- The sections: [top level](#top-level), [meta](#meta), [code](#code), [noise](#noise),
  [sweep](#sweep), [sampling](#sampling), [stopping](#stopping), [ablation](#ablation),
  [decoders](#decoderslabel), [runtime](#runtime)
- [Hashes](#hashes)
- [Examples](#examples)
- [Experiment specs](#experiment-specs-atomlossspec1)

## Loading rules

Every command loads a config with `atomloss.config.load_config` (a path, or a dict already parsed
from TOML) and validates the whole file before it does anything. The loader is strict:

- **Unknown keys** are errors at every level, with a spelling suggestion:
  `decoders.mle.timelimit: unknown key; did you mean 'time_limit'?`.
- **Types.** An integer field rejects booleans and floats. A float field accepts integers but
  rejects NaN and infinity. Arrays are TOML arrays, and a bare string where an array is expected is
  an error.
- **Enums** must be spelled exactly. Code enums (variants, experiments, bases, orders, sides,
  pattern types) use their upper-case names, for example `"MIDSWAP"`. Decoder `type`,
  `envelope` and the Envelope-BP `mode` use their lower-case values, for example
  `"envelope_mle"`. A misspelled value gets a suggestion and the list of valid values.
- **Required keys** are listed as *required* below. A missing one is an error.
- **Error messages** start with the dotted key path, so they point to the offending entry:
  `error: bad.toml: code.variant: unknown Variant 'MIDSWAPP'; did you mean 'MIDSWAP'?`.
  Commands exit with code 3 on any config error.

Some rules span several sections. They are checked when the `Config` object is built, so configs
built in Python are validated too:

- distances must suit the variant;
- noise multipliers must stay below the limits at the largest p;
- detector and observable tags must fit the experiment;
- the MILP decoders need some Pauli noise.

Three situations load with a `ConfigWarning` instead of an error:

- `herald_flip > 0` while both loss multipliers are 0: every herald would then be a false flag.
- An Envelope-MLE decoder on a schedule where a lost atom stays lost for many rounds:
  - Rotated memory or transversal CNOT;
  - Swap or Mid-SWAP with a CNOT order that never changes.

  There its loss-pattern tables exceed the enumeration limit (millions of combinations per
  measurement already at d = 3), and preparing the decoder fails with `PatternLimitError`. Use
  alternating orders (`x_order = ["N0", "N3"]`, `z_order = ["Z0", "Z3"]`) or another decoder.
- An Envelope-BP decoder whose mode enumerates the row patterns of its loss classes on such a
  schedule, for the same reason: `relay` (at d ≥ 5 only with a single-basis `detectors`
  filter), and `icm` / `prior_icm` with `icm_objective = "pattern"` at d ≥ 5.

**Normalization.** `Config.to_dict()` gives the *normalized* config: every default filled in,
inapplicable keys left out, enums as strings, detector tags sorted and numbers as floats where
the field is a float. Result files store this dict, and the [hashes](#hashes) are computed from
it. `atomloss info CONFIG` prints the normalized settings. `atomloss.config.dump_toml(cfg)` writes
them as TOML, which `atomloss gen` and `atomloss tune --write-config` use.

## A minimal config

Only `schema`, `[code].variant`, `[noise]`, `[sweep]`, `[sampling].seed` and one decoder are
required:

<!-- runnable -->
```python
from atomloss.config import config_hash, dump_toml, load_config, physics_hash

text = """
schema = "atomloss/1"

[code]
variant = "MIDSWAP"
x_order = ["N0", "N3"]
z_order = ["Z0", "Z3"]

[noise]
reset = 0.5
gate1 = 0.5
gate2 = 0.5
measure = 0.5
idle_pauli = 0.5
loss = 0.25
idle_loss = 0.25
herald_flip = 0.25

[sweep]
distances = [3, 5]
p = [0.006, 0.008]

[sampling]
seed = 1

[decoders.naive]
type = "naive_matching"
detectors = ["Z_0"]
"""
with open("minimal.toml", "w") as f:
    f.write(text)

cfg = load_config("minimal.toml")
assert cfg.meta.name == "minimal"  # from the file name
print(dump_toml(cfg))  # the normalized config: every default filled in
print(config_hash(cfg), physics_hash(cfg))
for point in cfg.points():  # distances x p, with absolute noise rates
    print(point.d, point.p, point.p_index, point.noise.gate2, point.noise.loss)
```

A typo is reported with its key path and the command exits with code 3:

<!-- runnable -->
```bash
sed 's/^seed = 1/sed = 1/' minimal.toml > typo.toml
uv run atomloss info typo.toml || echo "exit code $?"
```

## Top level

<!-- fields: config -->
| Key | Kind | Required | Hashed | Content |
|---|---|---|---|---|
| `schema` | string | yes | yes | must be `"atomloss/1"` |
| `meta` | table | no | no | name, description and tags ([meta](#meta)) |
| `code` | table | yes (`variant`) | yes | circuit to build ([code](#code)) |
| `noise` | table | yes | yes | noise multipliers of p ([noise](#noise)) |
| `sweep` | table | yes | yes | distances and p values ([sweep](#sweep)) |
| `sampling` | table | yes (`seed`) | yes | seed and sample layout ([sampling](#sampling)) |
| `stopping` | table | no | yes | loop sizes and stopping rule ([stopping](#stopping)) |
| `ablation` | table | no | yes | physics switches ([ablation](#ablation)) |
| `decoders` | table of tables | yes (one or more) | yes | `[decoders.<label>]` ([decoders](#decoderslabel)) |
| `runtime` | table | no | no | execution settings ([runtime](#runtime)) |

## [meta]

Descriptive only: `[meta]` is not hashed, so editing it does not invalidate a result.

<!-- fields: meta -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `name` | string | file stem | Name of the config. `load_config(path)` uses the file stem when the field is empty; analysis shows it in the `name` column. |
| `description` | string | `""` | Free text, shown by `atomloss info`. |
| `tags` | table of string / integer / float / bool | `{}` | Free-form labels, copied into the result file. Every tag becomes a column of `atomloss.analysis.load_results` and can be used in `--select key=value`. The campaign specs set `campaign`, `composition`, `pauli_share`, `loss_share` and one tag per axis. Names must be non-empty; float values must be finite. |

## [code]

Which circuit to build.

<!-- fields: code -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `variant` | string: `"ROTATED"`, `"SWAP"`, `"MIDSWAP"`, `"METEOR"`, `"METEORSWAP"`, `"TORIC_MIDSWAP"` | required | Surface-code schedule (table below). Planar variants need odd d ≥ 3, `TORIC_MIDSWAP` even d ≥ 4. |
| `experiment` | string: `"MEMORY"`, `"TRANSVERSAL_CNOT"`, `"TELEPORTATION"` | `"MEMORY"` | Logical experiment (table below). |
| `bases` | array of `"X"` / `"Z"` | depends on `experiment` | One initial (and final measurement) basis per patch. Default: `["Z"]` for MEMORY, `["Z", "Z"]` for TRANSVERSAL_CNOT. MEMORY takes exactly one basis, TRANSVERSAL_CNOT at least two. Not allowed for TELEPORTATION, whose protocol fixes `Z, X, Z`. An explicit empty list is an error. |
| `rounds_per_distance` | integer ≥ 1 | `3` | Syndrome-extraction rounds = `rounds_per_distance × d`. Not allowed for TELEPORTATION, which runs d teleportation cycles. |
| `x_order` | array of orders | `["N0"]` | CNOT order of the X stabilizers: round r uses `x_order[r % len]`, initialization uses `x_order[0]`. Non-empty. |
| `z_order` | array of orders | `["Z0"]` | The same for the Z stabilizers. |
| `cnot_pairs` | array of `[control, target]` patch indices | `[[0, 1]]` | TRANSVERSAL_CNOT only: transversal CNOTs applied after every round except the last. Pairs must name two different existing patches and be unique. Not allowed for the other experiments. |
| `refill` | string | `"UPON_MEASUREMENT"` | Atom refilling: a lost atom is replaced when it is measured. The only supported value. |

**Variants** (paper names in parentheses). Every variant runs four CNOT layers per round. They
differ in the lattice and in where the shuttling swap sits:

| `variant` | Lattice | Shuttling | Notes |
|---|---|---|---|
| `ROTATED` (Rotated) | planar | none | standard rotated surface code; a lost data atom stays lost until the final readout |
| `SWAP` (Swap) | planar | end swap in layer 3 | the layer-3 CNOT is reversed, data and ancilla atoms swap, the old data atom is measured, and an ideal CNOT applies the Pauli-frame correction |
| `MIDSWAP` (Mid-SWAP) | planar | swap right after layer 0 | logically trivial swap of an ancilla and its layer-0 partner |
| `METEOR` (Meteor) | planar | mid swap | unpaired data qubits of the swap layer are refreshed by boundary teleportation onto extra R ancillas |
| `METEORSWAP` (Meteor-Swap) | planar | end swap | Meteor boundaries with the Swap schedule |
| `TORIC_MIDSWAP` (Toric Mid-SWAP) | toric (periodic) | mid swap | even d ≥ 4, no boundaries |

The swap layers of Meteor and Meteor-Swap must have the same offset in `x_order` and `z_order`
in every round, which gives a common boundary. Their boundary offsets follow each round's order.

**Experiments:**

| `experiment` | Patches | Rounds | Observables |
|---|---|---|---|
| `MEMORY` | 1 | `rounds_per_distance × d` | one, the patch measured in its basis (`Z_0` or `X_0`) |
| `TRANSVERSAL_CNOT` | `len(bases)` ≥ 2 | `rounds_per_distance × d`, a CNOT layer of `cnot_pairs` between rounds | one per patch (`Z_k` / `X_k`); every decoder must name the one it predicts |
| `TELEPORTATION` | 3 | d cycles | one, patch 0 measured in Z at the end |

TELEPORTATION runs d cycles of one-bit teleportation 0 → 1 → 2. Every cycle re-initializes
patches 1 (X) and 2 (Z), teleports with transversal CNOTs and readouts (Z of patch 0, then X of
patch 1), applies the frame corrections as ideal CNOTs, and shuttles the atoms of patch 2 back to
patch 0. It has no syndrome-extraction rounds, so `noiseless_final_round` has no effect
on it.

**Orders.** Each order lists the data partner of an ancilla in the four CNOT layers, as
offsets (dx, dy) with y growing downwards. TL means (−1, −1), TR (1, −1), BL (−1, 1) and
BR (1, 1).

| Order | Layers | Order | Layers |
|---|---|---|---|
| `Z0` | TL, TR, BL, BR | `N0` | TL, BL, TR, BR |
| `Z1` | TR, TL, BR, BL | `N1` | TR, BR, TL, BL |
| `Z2` | BL, BR, TL, TR | `N2` | BL, TL, BR, TR |
| `Z3` | BR, BL, TR, TL | `N3` | BR, TR, BL, TL |

"Z" orders visit the two top data qubits first, and "N" orders the two left ones. Z3 and N3
reverse Z0 and N0. The paper's alternating schedule is `x_order = ["N0", "N3"]`,
`z_order = ["Z0", "Z3"]`.

## [noise]

Every field is a **multiplier of the swept physical error rate p**: at a point with error rate
p, the absolute rate is `multiplier × p`. All eight fields are required, so a config never
silently depends on a default noise model. The paper's composition `pX_lY` uses Pauli
multipliers X (1e-8 when X = 0) and loss multipliers Y/2.

<!-- fields: noise -->
| Field | Type | Default | Where it acts (absolute rate r = multiplier × p) |
|---|---|---|---|
| `reset` | float ≥ 0 | required | `DEPOLARIZE1(1.5 r)` after every reset `R` / `RX`, a flip probability of r |
| `gate1` | float ≥ 0 | required | one-qubit gate error. The CSS circuits built here have no one-qubit gates, so it does not change the circuit; it is still hashed and validated. |
| `gate2` | float ≥ 0 | required | `DEPOLARIZE2(r)` after every CX |
| `measure` | float ≥ 0 | required | `DEPOLARIZE1(1.5 r)` before every measurement |
| `idle_pauli` | float ≥ 0 | required | `DEPOLARIZE1(r)` on the data qubits that idle while their patch runs CNOTs |
| `loss` | float ≥ 0 | required | `I_ERROR[loss](r)`, a loss event, after every reset and on both qubits after every CX |
| `idle_loss` | float ≥ 0 | required | `I_ERROR[loss](r)` on the idling data qubits |
| `herald_flip` | float ≥ 0 | required | probability that a measurement's loss herald is flipped, which gives a missed loss or a false flag. Applied by the sampler, not by the circuit. |

Shuttling swaps are always noiseless. With `[ablation].x_error_instead_of_depolarize`, the
reset, gate and idle channels become `X_ERROR` with the same argument; measurement noise stays
depolarizing.

Rules, with p_max the largest value of `[sweep].p`:

- every multiplier is ≥ 0, and at least one is > 0;
- `p_max × multiplier ≤ 0.5` for every field;
- `1.5 × p_max × reset ≤ 0.75` and `1.5 × p_max × measure ≤ 0.75`, which keeps the `DEPOLARIZE1`
  arguments valid;
- Envelope-MLE and Average-MLE need a Pauli multiplier > 0 among reset, gate2, measure and
  idle_pauli (gate1 does not count: the circuits have no one-qubit gates). Without Pauli noise
  their MILP is infeasible on any syndrome that loss alone cannot explain. Use a tiny
  regulariser such as 1e-8, as the paper's pure-loss configs do.

## [sweep]

<!-- fields: sweep -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `distances` | array of integers | required | Code distances, non-empty and unique; parity per variant (odd ≥ 3 planar, even ≥ 4 toric). |
| `p` | array of floats | required | Physical error rates, non-empty and unique, each in (0, 0.5]. |

The points are `distances × p` in the listed order, distance-major. `p_index` is the position of p
in the list, and `--points` selections and result points use it. A p value enters the RNG through
its exact IEEE-754 bits, so `0.0103` and `0.010300000000000001` are different points with
different samples. Grids centred on thresholds come from `atomloss gen`
([specs](#experiment-specs-atomlossspec1)); a config always lists its values explicitly.

## [sampling]

Everything that, together with the physics, fixes the sample stream.

<!-- fields: sampling -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `seed` | integer in [0, 2⁶³) | required | Root of every block seed. There is no random default: an unseeded run would not be reproducible. |
| `shots_per_pattern` | integer ≥ 1 | `1` | m: shots that share one loss pattern, each with independent Pauli noise and herald flips. m = 1 is the most efficient per decoded shot. With m > 1 the shots of a pattern are correlated; the estimators use the cluster variance over patterns ([estimators](results-format.md#estimators)). |
| `block_patterns` | integer ≥ 1 | `4096` | Loss patterns per RNG block, the unit of seeding. Part of the sample identity: changing it changes the samples, but not their distribution. |
| `patterns` | table | `{ type = "BERNOULLI" }` | How loss patterns are drawn ([sampling.patterns]). |

### [sampling.patterns]

<!-- fields: sampling.patterns -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `type` | string: `"BERNOULLI"`, `"FIXED_COUNT"`, `"FIXED_POSITION"` | `"BERNOULLI"` | BERNOULLI: every loss event happens independently with its probability (the physical model). FIXED_COUNT: exactly `count` loss events per pattern, chosen uniformly. FIXED_POSITION: the events `positions` are lost in every pattern. |
| `count` | integer ≥ 1 | — | FIXED_COUNT only (required there, not allowed otherwise). |
| `positions` | array of loss-event indices | — | FIXED_POSITION only (required and non-empty there, not allowed otherwise). Indices follow the flat order of the `I_ERROR[loss]` targets; `atomloss circuit CONFIG -d D -p P -f stats` and `atomloss.circuits.visualize.loss_sites` list them. Unique; stored sorted. |

## [stopping]

The stopping rule is per point and per decoder, and every count is in **shots**.

<!-- fields: stopping -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `min_errors` | integer ≥ 0 | `300` | A decoder stops at a loop boundary once it has `min_errors` logical errors ... |
| `min_loops` | integer ≥ 1 | `1` | ... and at least `min_loops` loops ran. |
| `first_loop_shots` | integer ≥ 1 | `20000` | Shots of loop 0. Not capped by `max_loop_shots`. |
| `growth` | float ≥ 1 | `1.5` | Loop k+1 has `min(int(shots of loop k × growth), max_loop_shots)` shots. |
| `max_loop_shots` | integer ≥ 1 | `40000` | Cap on the shots of loops 1, 2, .... |
| `max_shots` | integer ≥ 1 | `100000000` | Guard: total shots per point. The last loop is truncated so the total never exceeds it, and a decoder still short of `min_errors` then stops with status `max_shots`. |
| `max_seconds` | float ≥ 0 | `0.0` | Guard: wall time per point in seconds, checked at loop boundaries (status `max_time`); 0 turns it off. |

Loop sizes depend only on the loop index and this table, never on the data. A loop has
`ceil(shots / shots_per_pattern)` patterns. With the defaults the loops have 20000, 30000, 40000,
40000, ... shots. Every decoder that is still active decodes every shot of a loop. After a loop,
each decoder is checked against the rule, and a decoder that stops is inactive from the next
loop on. A point is finished when all its decoders have stopped. Decoders therefore share
samples and pair exactly, while each gets the error count it needs. The status of a decoder is
`done` (`min_errors` reached), `max_shots` or `max_time`. The point's status combines these, worst
first: `failed` > `max_time` > `max_shots` > `done`.

## [ablation]

Physics switches for ablation studies. They are hashed and change the circuit or the sampler.

<!-- fields: ablation -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `loss_on_data` | bool | `true` | Loss events on data qubits. |
| `loss_on_ancilla` | bool | `true` | Loss events on ancilla qubits. |
| `exclude_boundary_loss` | array of `"UP"`, `"DOWN"`, `"LEFT"`, `"RIGHT"` | `[]` | No loss on the data qubits of these patch boundaries. Unique; stored in UP, DOWN, LEFT, RIGHT order. |
| `x_error_instead_of_depolarize` | bool | `false` | Reset, gate and idle Pauli channels become `X_ERROR` with the same argument. |
| `noiseless_init` | bool | `false` | Patch initialization without noise. |
| `noiseless_final_round` | bool | `false` | The last syndrome-extraction round without noise (no effect on TELEPORTATION). |
| `pauli_free_sampling` | bool | `false` | The sampler drops every Pauli channel but keeps loss, heralds and the random outcome of lost measurements. The decoders still use the full noise model. |

## [decoders.\<label\>]

One table per decoder, at least one. The label is the decoder's name in results, logs and
`--decoder` options. It must start with a lower-case letter and use only lower-case letters,
digits and `_`. Labels keep their order.

<!-- fields: decoder -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `type` | string: `"envelope_mle"`, `"average_mle"`, `"envelope_matching"`, `"marginal_matching"`, `"naive_matching"`, `"envelope_bp"` | required | Decoder type (below). |
| `detectors` | array of tags | `[]` | Detector filter: the decoder sees the detectors whose tag set intersects this list. An empty list means all detectors. Unique; stored sorted. |
| `observable` | string tag | `""` | Observable to predict. `""` means the circuit's only observable, and is not allowed for TRANSVERSAL_CNOT, which has one observable per patch. |

**Tags.** The circuit tags each detector with the observables whose support it watches, as
comma-separated `{basis}_{patch}` strings such as `"Z_0"` or `"Z_0,Z_1"`. A detector without an
observable gets its own basis and patch. The observable of patch k measured in basis B has tag
`B_k`. The sampler always produces every detector and observable. Each decoder filters them
itself, which gives the same distribution as filtering before sampling, so one sample stream
serves all decoders. Rules:

- tags must have the form `X_k` / `Z_k` with k an existing patch;
- the observable's basis must be the basis that patch is measured in, for example `Z_1` for a Z
  patch 1;
- a non-empty `detectors` list must include detectors of the observable's basis, since only those
  can flag it;
- Envelope-Matching needs a non-empty filter of a single basis, for example `["Z_0"]` (one
  matching graph);
- Envelope-BP matches on its `matching_detectors`: tags of a single basis, the observable's, and
  among `detectors` when that list is not empty. A named `observable` must itself be one of them:
  `observable = "Z_1"` needs `matching_detectors = ["Z_1"]` (the default `["Z_0"]` is refused, as
  it would decode patch 1 on the graph of patch 0).

`atomloss info CONFIG` shows how every filter resolves at every distance.

The matching decoders are usually given the observable's basis (`detectors = ["Z_0"]`), and the
MILP decoders and Envelope-BP all detectors.

### MILP fields (Envelope-MLE, Average-MLE)

<!-- fields: milp -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `time_limit` | float > 0 | `60.0` | Gurobi `TimeLimit` per shot in seconds (wall clock, so timeouts depend on machine load). On a timeout the incumbent is used; without an incumbent the shot falls back to Naive Matching. Both cases count as solver timeouts. |
| `mip_gap` | float in [0, 1) | `0` | Gurobi `MIPGap`. With 0, Gurobi proves every solution optimal (or reports a time-limit hit); a relative gap can return a near-optimal solution of another logical class. |
| `work_limit` | float ≥ 0 | `0.0` | Gurobi `WorkLimit`, a deterministic work budget; 0 turns it off. A shot that hits it counts as a solver timeout (status `WORK_LIMIT`). |
| `hard_timeout` | float ≥ 0 | `0.0` | Per-shot deadline in seconds. The solver is terminated in-process, and the engine kills the worker if the shot still runs `hard_timeout` + 5 s after it started. Such a shot is redone with the Naive Matching prediction and counted as a hard timeout. 0 means `max(120, ceil(time_limit) + 60)`. |
| `gurobi_params` | table of integer / float / string | `{}` | Other Gurobi parameters, passed through, for example `{ Seed = 3, MIPFocus = 1 }`. Unknown names are rejected when the decoder is prepared. `TimeLimit`, `MIPGap` and `WorkLimit` are not allowed here (use the fields). The environment sets `Threads = 1` (one worker per core); a `Threads` entry here overrides it. |

### `envelope_mle` (Envelope-MLE)

Joint MILP over the Pauli DEM mechanisms and, for every heralded measurement, a one-hot choice
among the syndrome patterns its candidate loss events can produce. Each pattern is weighted by
`−ln(P / ΣP)`. Fields: the common ones, the MILP fields and:

<!-- fields: envelope_mle -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `envelope` | string: `"pauli"`, `"remove_gates"` | `"pauli"` | How a loss event becomes Pauli errors. `"pauli"` (Pauli Envelope) puts `X_ERROR(0.5)` and `Z_ERROR(0.5)` on the lost atom after the loss, after its one-qubit gates, before CXs where its role changes, and before its measurement. It is computed for all events in one DEM pass. `"remove_gates"` (Remove Gates) uses the DEM of the circuit with the event's gates removed; it costs one DEM per event and is cached on disk. |

### `average_mle` (Average-MLE)

Minimum-weight MILP on the loss-averaged DEM. Each heralded measurement contributes the
average, over its candidate loss events, of the Remove Gates DEMs of those events, weighted by
the events' probabilities. Fields: the common ones and the MILP fields. These DEMs keep the loss
randomisation `X_ERROR(0.5)` of lost measurements.

### `envelope_matching` (Envelope-Matching)

Minimum-weight matching. While a measurement is heralded, the graph-like edges of the envelope
rows of its candidate events are merged into the matching graph with weight
`w × scale × (mean weight of the loss-free graph)`. Here w is `w_time` for time-like edges (two
detectors at the same position) and `w_space` for all others, boundary edges included.

<!-- fields: envelope_matching -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `envelope` | string: `"pauli"`, `"remove_gates"` | `"pauli"` | Envelope of the edges, as for Envelope-MLE. |
| `scale` | float > 0 | `1.0` | Overall factor of the envelope edge weights. |
| `weights` | table `d<d> = [w_time, w_space]` | `{}` | Tuned weights per distance, each in [0, 10]; keys must be valid distances of the variant. A distance without an entry uses (0.1, 0.5) with a warning. Write the table with `atomloss tune --write-config`, or collect a weights table for the campaign specs with `atomloss tune --table`. |
| `zero_own_flip` | bool | `false` | The published rule's third class: a heralded measurement's own measurement-flip edge (the detectors whose definitions contain the measurement, and the observable if it does) gets weight 0 instead of its class weight, because the bit of a lost atom's measurement is random. Measurements whose flip is not an edge of the matching graph (e.g. X-type ancillas on the Z graph) are unchanged. With `weights = [0.25, 0.5]` this is the published three-class rule (0.25 w time-like, 0.5 w space-like, 0 on the own flip edge). Left out of the normalized config at `false`. |

Requires a single-basis detector filter (see Tags).

### `marginal_matching` (Marginal-Matching)

Minimum-weight matching. For each heralded measurement, the conditional marginal of each
candidate loss event is spread along the atom's path as X and Z errors with probability
`(1 − sqrt(1 − c)) / 2`, and the decomposed edges are merged into the graph. Only the common
fields.

### `naive_matching` (Naive Matching)

Loss-unaware baseline: PyMatching on the decomposed DEM of the loss-free noisy circuit, ignoring
heralds. Only the common fields. The MILP decoders use the same predictor as their fallback.

### `envelope_bp` (Envelope-BP)

Not one of the paper's decoders. Belief propagation on the undecomposed loss-free DEM of the
decoder's detectors (all of them by default), with one *exactly-one* factor per heralded
measurement: the atom was lost at exactly one of the measurement's candidate loss events, or the
herald is wrong. Events whose envelope rows are equal form one class; a class's prior is the
probability that the atom was first lost at one of its events, times `1 − herald_flip`, and the
null class has `herald_flip × P(no candidate event)`. Given the class, its rows are fair coins.
The posteriors become the edge weights of a matching graph on `matching_detectors`
(BeliefMatching), which PyMatching decodes. The options a mode does not use (table below) must
not be given (configs built in Python must keep their defaults) and are left out of the
normalized config. The options added later (`average_from`, `x_rematch`, the `gate_*` options,
the fast-kernel options `kernel` to `check_damping`, and `parallel_merge`) are also left out while
at their defaults, so configs written before they existed keep their hashes.

<!-- fields: envelope_bp -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `matching_detectors` | array of tags | `["Z_0"]` | Detectors of the matching graph: non-empty, one basis (the observable's), among `detectors` when that is not empty, and including a non-empty `observable` (e.g. `["Z_1"]` for `observable = "Z_1"`). Unique; stored sorted. |
| `envelope` | string: `"pauli"`, `"remove_gates"` | `"pauli"` | Envelope of the rows, as for Envelope-MLE. Every row must be a fair coin, which both envelopes give for the circuits of atomloss (`tools/envelope_bp_span.py` checks the remove-gates DEMs). |
| `mode` | string: `"belief_matching"`, `"z_belief_matching"`, `"relay"`, `"icm"`, `"prior_icm"`, `"prior_marginal"`, `"oracle"` | `"belief_matching"` | What is computed per shot (below). |
| `iterations` | integer ≥ 1 | `10` | BP iterations (flooding schedule); BP stops earlier once its hard decision satisfies the syndrome. In `relay`, the iterations of the first leg. |
| `average_from` | integer in [0, `iterations`] | `0` | `belief_matching`, `z_belief_matching`: k ≥ 1 matches on the mean of the posterior LLRs of iterations k, k + 1, …, `iterations` (1-based) instead of the last ones, which damps BP's period-2 oscillation; a shot whose BP converges (stops early) keeps the converged iteration's marginals, and fewer than k iterations keep the last ones. 0 = off. Both kernels (`kernel`) implement it. Left out of the normalized config at 0. |
| `exactly_one` | bool | `true` | `false`: no factors; every row of a heralded measurement is an independent prior at its prior marginal ½ Σ π_c over the classes that contain it (the OR relaxation). |
| `null_class` | bool | `true` | Model wrong heralds (the null class). |
| `edge_weight` | string: `"neg_log"`, `"llr"` | `"neg_log"` | Matching weight of an edge with posterior (or prior) flip probability q: `−ln q` (the BeliefMatching rule) or `ln((1 − q)/q)`. |
| `damping` | float in [0, 1) | `0.0` | Factor-to-row messages become `(1 − damping) × new + damping × old`. |
| `unflagged_prior` | bool | `false` | XOR every variable's prior with the rows of the losses whose herald is down (static, first order). |
| `unflagged_factors` | bool | `false` | Also attach an exactly-one-or-none factor (priors given no herald) to every measurement whose herald is down. Needs `exactly_one = true`; about twice the BP cost. |
| `min_sum` | bool | `false` | Normalized min-sum check updates instead of sum-product (the factors stay sum-product; in `icm` they become max-product). |
| `min_sum_alpha` | float in (0, 1] | `1.0` | Min-sum normalization; only with `min_sum = true`. |
| `x_rematch` | bool | `false` | `belief_matching`: two-pass correlated matching over the other basis. The detectors of the other basis on the same patches (`X_0` for `["Z_0"]`; BP must see them) are matched first with the same posteriors; every mechanism with a Z part whose X part lies on a matched X edge gets its Z edges reweighted to `min(w, −ln P(mechanism | X edge))`, and the Z matching is redone with these weights. One X and one extra Z matching per shot. Needs `edge_weight = "neg_log"`. Left out of the normalized config at `false`. |
| `gate_gap` | float ≥ 0 | `0.0` | `belief_matching`: soft-output gate. The matching also returns its complementary gap (weight of the best correction of the other logical class minus that of the best one; the observable must lie on the matching graph's boundary, as in memory and transversal-CNOT circuits). A shot with gap < `gate_gap` is decoded again with the Envelope-MLE MILP (HiGHS via SciPy, no Gurobi), whose prediction replaces BeliefMatching's. 0 = off. Needs `edge_weight = "neg_log"`. The MILP costs 0.3–1 s per gated shot at d = 5. Left out of the normalized config at 0. |
| `gate_prune` | float in [0, 0.5) | `1e-4` | `gate_gap > 0`: the gated MILP keeps only the Pauli mechanisms whose BP posterior is ≥ this (then ≥ 1e-3 × this, then all of them, if that MILP is infeasible). 0 keeps all. Left out of the normalized config at its default. |
| `gate_time_limit` | float > 0 | `60.0` | `gate_gap > 0`: HiGHS time limit per MILP solve [s] (a gated shot solves one MILP, more only when the pruned ones are infeasible); at the limit the best solution found is used, and a solve without one keeps BeliefMatching's prediction. Keep it generous: early incumbents are worse than BeliefMatching (a 0.2 s limit made the gate worse than no gate). Left out of the normalized config at its default. |
| `kernel` | string: `"reference"`, `"fast"` | `"reference"` | BP implementation of `belief_matching` / `z_belief_matching`. `"fast"` (`envelope_bp/fastbp.py`) sends the same messages with cheaper arithmetic (sum-product in the ratio domain exp(−LLR), min-sum in the LLR domain, linear-domain factors; agrees with `"reference"` to about 1e-9 except near the ±30 clip, where the reference's own rounding is about 1e-3) and enables the four options below. `average_from`, `x_rematch` and the `gate_*` options work with both kernels. |
| `schedule` | string: `"flooding"`, `"layered"` | `"flooding"` | `"layered"`: the checks are updated one after the other, each with the latest marginals (serial schedule); the factors still run once per iteration. Needs `kernel = "fast"`. |
| `factor_rule` | string: `"sum_product"`, `"max_product"` | `"sum_product"` | Exclusivity factor: classes summed out (exact marginals) or maximized (max-marginals, `max_c π_c ∏ φ`). With `min_sum = true` the latter is *max-sum*. Needs `kernel = "fast"`. |
| `min_sum_offset` | float in [0, 30] | `0.0` | Offset min-sum: check messages `min_sum_alpha × max(min ∣x∣ − min_sum_offset, 0)`. Only with `min_sum = true`; needs `kernel = "fast"`. |
| `check_damping` | float in [0, 1) | `0.0` | Check-to-variable LLRs become `(1 − check_damping) × new + check_damping × old`. Needs `kernel = "fast"`. |
| `parallel_merge` | string: `"xor"`, `"sum"` | `"xor"` | `belief_matching`, `z_belief_matching`: how the posteriors q_j of the variables that project onto one matching edge (same detectors and observable) combine. `"xor"`: as independent flips, q = ½[1 − Π(1 − 2q_j)]; `"sum"`: added, q = Σ q_j (the original BeliefMatching rule; the sum is clipped to [1e-14, 1 − 1e-14]). Both kernels. Not with `x_rematch` or `gate_gap > 0` (they use the XOR rule). Left out of the normalized config at `"xor"`. |
| `relay_legs` | integer ≥ 0 | `16` | `relay`: legs after the first. Each resets the messages, keeps the marginals as memory and draws a memory strength per variable. |
| `relay_iterations` | integer ≥ 1 | `30` | `relay`: iterations per leg. |
| `gamma0` | float in [−1, 1] | `0.0` | `relay`: memory strength of the first leg. |
| `gamma_min` | float in [−1, 1] | `0.0` | `relay`: strengths are uniform in [`gamma_min`, `gamma_max`]. |
| `gamma_max` | float in [−1, 1] | `0.5` | `relay`: upper end; `gamma_min` ≤ `gamma_max`. |
| `relay_stop_converged` | integer ≥ 0 | `0` | `relay`: stop after this many converged legs; 0 runs all legs. |
| `relay_seed` | integer ≥ 0 | `0` | `relay`: seed of the strengths, mixed with a hash of the shot's syndrome and heralds (the same in any task split). |
| `icm_objective` | string: `"pattern"`, `"class"` | `"pattern"` | `icm`, `prior_icm`: cost of a class choice. `"pattern"`: an Envelope-MLE-like objective, matched edge weights plus −ln P(pattern) of the rows used per measurement, with P from the class priors π_c (first loss along the path, × (1 − `herald_flip`), plus the null class) on the graph-like matching instance (Envelope-MLE's pattern weights −ln(P/ΣP) use the independent event probabilities, so the two costs differ); `"class"`: matching weight plus −ln π_c + n_c ln 2. |
| `icm_sweeps` | integer ≥ 1 | `1` | `icm`, `prior_icm`: coordinate-descent sweeps. |

| Mode | Per shot | Options used |
|---|---|---|
| `belief_matching` | BP on the decoder's detectors, then BeliefMatching on `matching_detectors` (and the gated Envelope-MLE, `gate_*`) | `iterations`, `average_from`, `exactly_one`, `null_class`, `edge_weight`, `damping`, `unflagged_prior`, `unflagged_factors`, `min_sum`, `min_sum_alpha`, `x_rematch`, `gate_gap`, `gate_prune`, `gate_time_limit`, `kernel`, `schedule`, `factor_rule`, `min_sum_offset`, `check_damping`, `parallel_merge` |
| `z_belief_matching` | the same with BP on `matching_detectors` only | as `belief_matching` without `x_rematch` and the `gate_*` options |
| `relay` | relay legs (memory BP); the prediction of the converged leg with the least exact joint cost, else BeliefMatching of the first leg | as `belief_matching` without `exactly_one`, `average_from`, `x_rematch`, the `gate_*` options, the fast-kernel options (`kernel` … `check_damping`) and `parallel_merge`, and the `relay_*` / `gamma*` options |
| `icm` | on `matching_detectors`: BP class posteriors, then coordinate descent over the class of every heralded measurement, every choice scored by one class-conditioned matching | `iterations`, `null_class`, `min_sum`, `min_sum_alpha`, `icm_objective`, `icm_sweeps` |
| `prior_icm` | the same search started from the most likely class a priori | `null_class`, `icm_objective`, `icm_sweeps` |
| `prior_marginal` | one matching on `matching_detectors` with the rows at their prior marginals | `null_class`, `edge_weight` |
| `oracle` | one matching with the true class of every heralded measurement (a diagnostic bound; the run then samples the true loss patterns) | none |

`relay`, and `icm` / `prior_icm` with the `"pattern"` objective, enumerate the row subsets of
every class. On schedules where a lost atom stays lost for many rounds (fixed CNOT orders on Swap
or Mid-SWAP, Rotated) this exceeds the limit of Envelope-MLE's pattern tables (`relay` from
d = 3 on, or from d = 5 on with a single-basis `detectors` filter; the class searches from d = 5
on), so such configs load with a `ConfigWarning` and preparing the decoder fails with
`PatternLimitError`.

A matching decoder whose syndrome has no perfect matching predicts 0 for that shot and counts it
as `unmatched`. This happens, for example, in a pure-loss circuit whose loss-free DEM is empty.

## [runtime]

Execution settings. `[runtime]` is not hashed, and command-line options override it.

<!-- fields: runtime -->
| Field | Type | Default | Meaning and rules |
|---|---|---|---|
| `workers` | integer ≥ 0 | `0` | Worker processes. 0 means auto: available CPUs − 2. `--workers N`, `physical` (physical cores − 2) or `auto` override it. |
| `chunk_seconds` | float > 0 | `30.0` | Target duration of one worker task; the scheduler sizes tasks from measured costs. Does not change the data. |
| `save_shots` | bool | `false` | Also write per-shot predictions and statuses (`<stem>.shots/*.npz`, see [results-format.md](results-format.md#per-shot-files)). `--save-shots`. |
| `save_syndromes` | bool | `false` | Also write the sampled detection events and heralds (`*.syndromes.npz`). `--save-syndromes`. |
| `log_level` | string: `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`, `"CRITICAL"` | `"INFO"` | Log level of the run. `--log-level`. |

## Hashes

`atomloss.config` computes three content hashes, each `"sha256:<hex>"` over the canonical JSON of
parts of the normalized config:

| Hash | Covers | Meaning |
|---|---|---|
| `config_hash` | everything except `[meta]` and `[runtime]` | Equal hashes give the same result file. A result or ledger whose hash differs from its config is *stale*: `run` refuses to resume it without `--force`, and `batch` follows `--on-stale`. |
| `physics_hash` | `schema`, `[code]`, `[noise]`, `[ablation]`, `[sampling]` | Everything that fixes the sample stream: configs with equal physics hashes share their samples at every common (d, p), whatever their sweep, stopping or decoders. |
| `decoder_hash` | physics plus one `[decoders.<label>]` table | What fixes one decoder's predictions. |

## Examples

`configs/examples/` holds annotated configs:

| File | What it shows |
|---|---|
| [`quick.toml`](../configs/examples/quick.toml) | a d = 3 run that takes seconds (the README quickstart), with Naive Matching and Envelope-MLE |
| [`memory_midswap.toml`](../configs/examples/memory_midswap.toml) | every decoder type on one Mid-SWAP memory config: one sampling pass, paired results |
| [`transversal_cnot.toml`](../configs/examples/transversal_cnot.toml) | two patches with a transversal CNOT; every decoder names its observable `Z_1` |
| [`teleportation.toml`](../configs/examples/teleportation.toml) | Rotated teleportation, whose protocol fixes bases and cycles |

Configs can also be built in Python. `Config` and its sections are frozen dataclasses, validated
on construction:

<!-- runnable -->
```python
import dataclasses

from atomloss.config import ConfigError, NaiveMatchingConfig, load_config

cfg = load_config("configs/examples/memory_midswap.toml")
print([(label, dec.type.value) for label, dec in cfg.decoders.items()])
small = dataclasses.replace(
    cfg,
    sweep=dataclasses.replace(cfg.sweep, distances=(3,)),
    decoders={"naive": NaiveMatchingConfig(detectors=("Z_0",))},
)
print(small.points())
try:
    dataclasses.replace(cfg, sweep=dataclasses.replace(cfg.sweep, distances=(4,)))
except ConfigError as exc:
    print("rejected:", exc)  # sweep.distances[0]: MIDSWAP needs odd d >= 3, got 4
```

## Experiment specs (`atomloss.spec/1`)

A spec describes a campaign as *axes* of partial configs. `atomloss gen SPEC.toml` expands it into
the Cartesian product of its axes, writes one `atomloss/1` config per combination and writes a
manifest for `atomloss batch`. The campaign specs of the paper are in `specs/`, with notes in
[specs/README.md](../specs/README.md).

<!-- runnable -->
```bash
mkdir -p specs
cat > specs/demo.toml <<'EOF'
schema = "atomloss.spec/1"
description = "demo: two variants x three Pauli/loss mixes, two matching decoders"
out = "configs/demo/{variant}/{composition}.toml"
manifest = "configs/demo/manifest.txt"
combine_axes_into_decoders = ["decoder"]

[base]
meta.tags.campaign = "demo"
sampling = { seed = 48 }
stopping = { min_errors = 100, first_loop_shots = 2000, max_loop_shots = 4000 }
sweep.distances = [3, 5]
sweep.p = { center = 0.01, offsets = [-1, 0, 1], step = 0.0008, normalize = "composition" }

[axes.variant]
swap = { code = { variant = "SWAP", x_order = ["N0", "N3"], z_order = ["Z0", "Z3"] } }
mid_swap = { code = { variant = "MIDSWAP", x_order = ["N0", "N3"], z_order = ["Z0", "Z3"] } }

[axes.composition]
type = "pauli_loss_mix"
pauli = [0.0, 0.5, 1.0]

[axes.decoder]
marginal = { decoders.marginal = { type = "marginal_matching", detectors = ["Z_0"] } }
naive = { decoders.naive = { type = "naive_matching", detectors = ["Z_0"] } }

[[override]]
when = { composition = ["p1.0_l0.0"] }
set = { "sweep.distances" = [3, 5, 7] }
EOF
uv run atomloss gen specs/demo.toml --list      # the planned configs, nothing written
uv run atomloss gen specs/demo.toml             # writes 6 configs and the manifest
uv run atomloss gen specs/demo.toml --check     # exit 0: up to date
cat configs/demo/manifest.txt
grep -A 2 '^\[sweep\]' configs/demo/mid_swap/p0.5_l0.5.toml
uv run atomloss batch configs/demo/manifest.txt --dry-run
```

`p0.5_l0.5` has Pauli multipliers 0.5 and loss multipliers 0.25, so its weight is
w = 0.5 + 0.25 = 0.75 and its grid is `0.01 + k × 0.0008 / 0.75`, k = −1, 0, 1.

### Top-level keys

<!-- fields: spec -->
| Key | Required | Meaning |
|---|---|---|
| `schema` | yes | `"atomloss.spec/1"` |
| `description` | no | default `meta.description` of every config |
| `out` | yes | output path template, relative to `--out-dir` and ending in `.toml`, e.g. `"configs/x/{variant}/{composition}{dset.suffix}.toml"`; two combinations with the same path are an error |
| `manifest` | no | path of the manifest to write: two `#` header lines, then one config path per line, relative to the manifest's directory |
| `combine_axes_into_decoders` | no | axes whose entries become the decoders of one config (see below) |
| `tables` | no | `name = "path.toml"`: lookup tables, paths relative to the spec file |
| `base` | no | partial config deep-merged first into every combination |
| `axes` | no | `[axes.<name>]`: explicit entries or a generator |
| `exclude` | no | `[[exclude]]` rules: drop the combinations they match |
| `override` | no | `[[override]]` rules: `when` (a rule) and `set` (a partial config with dotted keys) |

A *partial config* is a table with any of the config's top-level sections. Unknown sections are
errors, and the complete configs are validated by the normal loader.

### Axes and merging

An **explicit axis** maps entry keys to partial configs: `swap = { code = { variant = "SWAP" } }`.
Entry keys become file names, so they use letters, digits and `_.+-`. An entry may carry
template variables in a `vars` table, which is not part of the config, for example
`base = { sweep.distances = [3, 5, 7], vars.suffix = "" }`.

A **generated axis** `type = "pauli_loss_mix"` makes one entry per Pauli share X:

<!-- fields: spec.pauli_loss_mix -->
| Key | Default | Meaning |
|---|---|---|
| `type` | — | `"pauli_loss_mix"` |
| `pauli` | required | Pauli shares X, e.g. `[0.0, 0.1, ..., 1.0]` |
| `loss` | `1 − X` | loss shares Y, one per X (default Y = 1 − X, rounded to 12 digits) |
| `loss_factor` | `0.5` | loss multipliers = Y × loss_factor (the paper's Y/2) |
| `pauli_floor` | `1e-8` | Pauli multiplier used when X = 0, which keeps the MILP decoders feasible |
| `name` | `"p{X}_l{Y}"` | entry-key template, e.g. `p0.5_l0.5` |

Each entry sets `reset = gate1 = gate2 = measure = idle_pauli = X` (or `pauli_floor`) and
`loss = idle_loss = herald_flip = Y × loss_factor`. It provides the variables `X`, `Y`, `pauli`,
`loss` (the multipliers) and `weight = pauli + loss`, and the tags `<axis>`, `pauli_share` and
`loss_share`.

**Merge order.** For every combination of axis entries (first axis outermost) the partial
configs are deep-merged in this order:

1. `[base]`;
2. the entry of every axis, in axis order;
3. every matching `[[override]]`, in file order.

Tables merge key by key; any other value, lists included, replaces the previous one. Lookups and
grids (below) are values and replace too. Combinations matched by an `[[exclude]]` rule are
dropped. A rule such as `variant = ["meteor"], dset = ["d9"]` matches when every listed axis has
one of the listed entries. In `[[override]].set`, keys are dotted paths, and `decoders.*.<key>`
sets a key of every decoder of the combination.

**Templates.** `out`, lookup keys and the generator's `name` are `str.format` templates over the
axes: `{axis}` is the entry key and `{axis.var}` one of its variables. Format specs work
(`{composition.X:.1f}`), and unknown names are errors.

### Lookups and grids

A **lookup** `{ lookup = NAME, key = TEMPLATE | [TEMPLATE, ...] }` may appear anywhere in a
partial config. It is replaced by the value of table `NAME` at that key; a list of templates
walks nested tables.

<!-- fields: spec.lookup -->
| Key | Meaning |
|---|---|
| `lookup` | name of a table in `[tables]` |
| `key` | key template, or a list of them for nested tables |
| `select` | a field of the found table, or a list of fields (e.g. `["w_time", "w_space"]`) |
| `default` | value used when the key is missing (else an error) |
| `per_distance` | `true`: build `{ d<d> = value }` over `sweep.distances` with `{d}` in the key (the Envelope-Matching `weights` format) |
| `optional` | `true` (only with `per_distance`, not with `default`): leave out the distances whose key is missing; a table without any of them gives `{}`, the same config as without the key (for `weights`: the default weights) |

`sweep.p` may be an explicit list, a lookup, or a **centred grid**:

<!-- fields: spec.grid -->
| Key | Meaning |
|---|---|
| `center` | a number or a lookup (e.g. a threshold from a table written by `atomloss plot threshold-vs-composition --table`) |
| `offsets` | grid offsets k, e.g. `[-2, -1, 0, 1, 2]` |
| `step` | spacing in total physical error rate |
| `normalize` | `"none"`, or the name of a `pauli_loss_mix` axis: p_k = center + k × step / w with the entry's weight w (1 for `"none"`), so every composition gets the same spacing in w × p |

The paper campaigns with p grids read them from `specs/tables/<campaign>_grids.toml`, which list
each campaign's p grid explicitly, as exact floats (p enters every block seed bit for bit).

### Decoders, tags and names

- **`combine_axes_into_decoders = ["decoder"]`.** Combinations that differ only in the listed
  axes become one multi-decoder config. Its decoders share samples and are paired, and each
  stops on its own `min_errors`. Everything except `[decoders]` must then be equal, `out` must
  not use those axes, and decoder labels must not clash.
- **Tags.** Every axis that is not combined into decoders tags its configs with
  `meta.tags.<axis> = <entry key>`, unless the partial config sets that tag. A `pauli_loss_mix`
  axis adds `pauli_share` and `loss_share`.
- **Names.** `meta.name` defaults to the output file stem, and `meta.description` to the spec's
  `description`.

**Writing.** `atomloss gen` compares the configs with the files on disk semantically:

- equal files are left alone;
- missing files are written atomically;
- files that differ are only overwritten with `--force`, since they may hold weights written by
  `atomloss tune --write-config`.

`--check` writes nothing. It exits 1 when a config or the manifest differs, or when an unplanned
`*.toml` lies under the output root. Every generated config goes through `load_config`, and its
warnings are re-emitted with the output path.
