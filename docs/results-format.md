# Results format

A run of one config writes one **result file** in the format `atomloss.result/1`. The file holds
the normalized config, its hashes and provenance, and per point (d, p) the *sufficient
statistics* of every decoder. Every estimator is computed from those statistics, and two result
files can be merged exactly. Next to the result file are a **ledger**, used for crash-safe
resume, and optionally **per-shot files**. This page describes all three, the estimators, the
seed layout, and what is reproducible.

Contents:

- [Files](#files)
- [Result file](#result-file): [top level](#top-level), [provenance](#provenance),
  [points](#points), [decoder statistics](#decoder-statistics), [pair statistics](#pair-statistics)
- [Estimators](#estimators)
- [Ledger](#ledger)
- [Per-shot files](#per-shot-files)
- [Sample layout and seeds](#sample-layout-and-seeds)
- [Reproducibility](#reproducibility)
- [rng_layout: the sample layout version](#rng_layout-the-sample-layout-version)

## Files

| Path | Content |
|---|---|
| `<results-root>/<rel>.json` | the result file; `<rel>` is the config's path relative to `--configs-root` (default `configs`, results root `results`), so `configs/a/b.toml` → `results/a/b.json`. A config outside the configs root goes to `<results-root>/<stem>.json`, with a warning, and never next to the config. |
| `<results-root>/<dir>/.<stem>.ledger.jsonl` | the resume ledger ([below](#ledger)) |
| `<results-root>/<dir>/<stem>.shots/` | per-shot files, written only with `save_shots` / `save_syndromes` |
| `*.bak` | a fresh start (`--no-resume`, `--force`, `batch --no-skip-existing`) moves the previous result, ledger and shot directory aside instead of deleting them |

Result files are strict JSON (no NaN or Infinity) and are validated when they are written and
when they are read. Unknown keys are errors. The file is written atomically (temporary file,
`fsync`, `os.replace`), so a reader never sees a partial file. During a run it is rewritten after
every completed loop, at most every 0.5 s, and once more at the end. In Python:
`atomloss.results.load_result(path)` / `ResultFile.load(path)` and `ResultFile.save(path)`.

## Result file

The runnable examples on this page use a small matching-only config. Two shots share each loss
pattern (m = 2), and per-shot output is on. The config is run three times:

1. on one worker, for the d = 3 points only;
2. resumed on three workers for the rest;
3. from scratch on two workers.

<!-- runnable: slow -->
```bash
mkdir -p configs/docs
cat > configs/docs/repro.toml <<'EOF'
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
p = [0.006, 0.01]

[sampling]
seed = 2024
shots_per_pattern = 2
block_patterns = 500

[stopping]
min_errors = 100
first_loop_shots = 2000
max_loop_shots = 4000

[decoders.marginal]
type = "marginal_matching"
detectors = ["Z_0"]

[decoders.naive]
type = "naive_matching"
detectors = ["Z_0"]

[runtime]
save_shots = true
EOF
uv run atomloss run configs/docs/repro.toml --workers 1 --points d=3 --log-level WARNING
uv run atomloss run configs/docs/repro.toml --workers 3 --log-level WARNING   # resumes, adds d=5
cp results/docs/repro.json resumed.json
uv run atomloss run configs/docs/repro.toml --workers 2 --no-resume --log-level WARNING
ls -a results/docs results/docs/repro.shots | head -12
uv run atomloss status results/docs/repro.json
```

### Top level

<!-- fields: result -->
| Key | Type | Content |
|---|---|---|
| `format` | string | `"atomloss.result/1"` |
| `config` | object | the normalized config (`Config.to_dict()`, every default filled in) |
| `config_hash` | string | `"sha256:..."` of the config without `[meta]` and `[runtime]` ([hashes](config-reference.md#hashes)) |
| `physics_hash` | string | `"sha256:..."` of `schema`, `[code]`, `[noise]`, `[ablation]`, `[sampling]`: what fixes the samples |
| `rng_layout` | integer | version of the sample layout ([below](#sample-layout-and-seeds)); the current layout is 1, and a result of any other layout cannot be resumed or merged ([below](#rng_layout-the-sample-layout-version)) |
| `provenance` | object | software, host and command ([below](#provenance)) |
| `status` | string | the worst point status: `running` > `failed` > `max_time` > `max_shots` > `done` |
| `points` | array | one object per point that has data or was selected ([below](#points)) |

### Provenance

<!-- fields: provenance -->
| Key | Content |
|---|---|
| `atomloss` | atomloss version |
| `git` | `{commit, dirty}` of the atomloss checkout (`dirty` ignores untracked files); null outside a git checkout |
| `python` | Python version |
| `packages` | versions of stim, numpy, scipy, pymatching, gurobipy and matplotlib (those installed) |
| `host` | host name |
| `platform` | `platform.platform()` |
| `cpu` | CPU model |
| `logical_cpus` | `os.cpu_count()` |
| `available_cpus` | `os.process_cpu_count()` (CPU affinity) |
| `workers` | worker processes of the run |
| `command` | the command line |
| `created` | UTC time of the first run (kept when resuming) |
| `updated` | UTC time of the last write |
| `config_path` | the config file the run read |
| `engine` | scheduler statistics of the last run: `tasks`, `retries`, `hard_timeout_kills`, `crashes`, `workers`, `workers_spawned`, `busy_seconds`, `worker_seconds`, `utilisation`, `wall_seconds`, `configs`, `points`, `max_active_points` |

`atomloss merge` adds `merged_from` (one entry per input).

### Points

<!-- fields: point -->
| Key | Type | Content |
|---|---|---|
| `d` | integer | code distance |
| `p` | float | physical error rate (exactly the value of `[sweep].p`) |
| `p_index` | integer | position of `p` in `[sweep].p`; `(d, p_index)` identifies the point |
| `rounds` | integer | the circuit's syndrome-extraction rounds (teleportation: cycles); the analysis uses it for per-round rates |
| `status` | string | `running`, `done` (every decoder reached `min_errors`), `max_shots`, `max_time` (a guard stopped a decoder) or `failed` |
| `circuit` | object | size of the point's circuit ([below](#circuit)) |
| `loops` | integer | completed loops |
| `loop_shots` | array of integers | shots of each completed loop (the loop schedule of [stopping](config-reference.md#stopping)) |
| `seconds` | object | wall-clock seconds: `build` (circuit), `prepare_<label>` and `prepare` (decoder preparation in the parent), `sample` (summed over tasks), `decode_<label>` (summed over tasks), `wall` (from the point's start to its end) |
| `decoders` | object | label → [decoder statistics](#decoder-statistics) |
| `paired` | object | `"a|b"` → [pair statistics](#pair-statistics) for every pair of decoders, a before b in config order |
| `extra` | object | annotations: `decoder_status` (label → `done` / `max_shots` / `max_time` / `running`), `decoder_kind` (label → `milp` / `matching`), `decoder_errors` (label → error text of a decoder that failed), `error` (why the point failed) |

#### Circuit

<!-- fields: circuit -->
| Key | Content |
|---|---|
| `sha256` | sha256 of the circuit text (`str(circuit)`, which rounds probabilities to 6 digits) |
| `num_qubits` | qubits |
| `num_detectors` | detectors (all of them; decoders filter their own) |
| `num_observables` | observables |
| `num_measurements` | measurements |
| `num_loss_sites` | loss events, i.e. targets of `I_ERROR[loss]` |

### Decoder statistics

Each loss pattern i is decoded on m shots, and it fails on k_i of them. A decoder's statistics at
a point are:

<!-- fields: decoder_stats -->
| Key | Type | Content |
|---|---|---|
| `patterns` | integer | n, the number of loss patterns |
| `m` | integer | shots per pattern (`shots_per_pattern`) |
| `shots` | integer | N = n m |
| `errors` | integer | E = Σ k_i, the logical errors |
| `sum_sq` | integer | Q = Σ k_i² (equal to E for m = 1) |
| `solver_timeouts` | integer | shots with status 1, 2 or 3 (solver time or work limit) |
| `hard_timeouts` | integer | shots with status 5 (hard timeout) |
| `flag_no_candidate` | integer | shots with status 4 |
| `unmatched` | integer | shots with status 6 (optional on load; a missing count reads as 0) |
| `decode_seconds` | float | decoder wall time summed over tasks (core-seconds) |
| `ler` | float or null | derived: E/N |
| `ler_se` | float or null | derived: sqrt of the cluster variance |
| `ci95` | [float, float] | derived: 95 % Wilson interval |

The derived values are written for convenience and ignored on load; `DecoderStats` recomputes
them as properties. Loading checks consistency, for example `E ≤ Q ≤ min(m E, E²)` and
`n Q ≥ E²`.

**Per-shot status codes** (`atomloss.decoders.base.Status`; codes are only appended, never
renumbered):

| Code | Name | Meaning | Prediction used | Counted in |
|---|---|---|---|---|
| 0 | `OK` | solved (MILP) or matched | decoder's | — |
| 1 | `TIMEOUT_INCUMBENT` | Gurobi `TimeLimit` hit with an incumbent | incumbent | `solver_timeouts` |
| 2 | `TIMEOUT_NO_INCUMBENT` | `TimeLimit` hit without an incumbent | Naive Matching | `solver_timeouts` |
| 3 | `WORK_LIMIT` | Gurobi `WorkLimit` hit | incumbent, else Naive Matching | `solver_timeouts` |
| 4 | `FLAG_NO_CANDIDATE` | a heralded measurement that no loss event can explain (e.g. a flipped herald): its constraint is dropped and the shot is still solved | decoder's | `flag_no_candidate` |
| 5 | `HARD_TIMEOUT` | the shot passed the hard timeout (solver terminated, or worker killed and the task redone) | Naive Matching | `hard_timeouts` |
| 6 | `UNMATCHED` | matching decoders: the syndrome has no perfect matching | 0 | `unmatched` |

A shot gets one code. The priority is HARD_TIMEOUT > solver limits > UNMATCHED >
FLAG_NO_CANDIDATE > OK. Shots without a herald and with an all-zero syndrome predict 0 without a
solve (OK).

### Pair statistics

All decoders of a point decode the same shots, as long as both are still active, so every pair
(a, b) has exact paired statistics over the shots both decoded:

<!-- fields: pair_stats -->
| Key | Content |
|---|---|
| `shots` | shots decoded by both (a whole number of patterns; fewer than either decoder's shots when one stopped earlier) |
| `a_only` | shots where only a failed |
| `b_only` | shots where only b failed |
| `sum_ka_kb` | S = Σ_i k_a,i k_b,i over the shared patterns (for m = 1: shots where both failed) |

## Estimators

`atomloss.results.stats` and the `DecoderStats` properties compute everything from (n, m, E, Q).
The notation follows the decoder statistics above.

**Logical error rate.** p̂ = E / N with N = n m.

**Cluster variance.** The per-pattern rates k_i / m are i.i.d. across patterns, while the m
shots of a pattern are correlated through the shared loss pattern. Their unbiased sample variance
is

    s1² = (Q / m² − n p̂²) / (n − 1),

and the variance of p̂ is

    Var(p̂) = s1² / n = (n Q − E²) / (n² (n − 1) m²)

(the code evaluates the integer form exactly). For m = 1, Q = E and this is p̂(1 − p̂)/(n − 1),
the binomial variance up to n/(n − 1). For n = 1 the binomial p̂(1 − p̂)/m is used. `ler_se`
is sqrt(Var(p̂)). No separate within-pattern term p̂(1 − p̂)/(n m) is added: the per-pattern
rates already contain the within-pattern binomial noise.

**95 % interval.** A Wilson interval with the effective sample size of the cluster variance:

    n_eff = min(N, p̂(1 − p̂) / Var(p̂))        (n_eff = n when E = 0 or E = N)
    center = (p̂ + z²/(2 n_eff)) / (1 + z²/n_eff)
    half   = z sqrt(p̂(1 − p̂)/n_eff + z²/(4 n_eff²)) / (1 + z²/n_eff)
    ci95   = [center − half, center + half] clipped to [0, 1],   z = 1.959963984540054

With no errors the data carry no information about clustering. n_eff = n is the conservative end
of n ≤ n_eff ≤ N (for m = 1 it equals N).

**Paired covariance** of decoders A and B. With n_AB = shots / m shared patterns (the prefix that
both decoded) and full-sample rates p̂_A = E_A/(n_A m), p̂_B = E_B/(n_B m):

    s_AB = (S / m² − n_AB p̂_A p̂_B) / (n_AB − 1)
    Cov(p̂_A, p̂_B) = n_AB s_AB / (n_A n_B)

When both decoded the same n patterns this reduces to `(S/m² − n p̂_A p̂_B) / ((n − 1) n)`.
It is 0 when fewer than two patterns are shared.

**Ratio** R = p̂_A / p̂_B, with the delta-method error of ln R:

    Var(ln R) = Var_A / p̂_A² + Var_B / p̂_B² − 2 Cov_AB / (p̂_A p̂_B)
    ci95 = R exp(± z sqrt(Var(ln R)))

Decoders that decoded the same shots are strongly positively correlated, so the paired interval
is much narrower than an unpaired one. `atomloss analyze compare` uses it whenever both decoders
come from one result file. With zero errors on either side, ln R is undefined: the interval is
(0, ∞).

**McNemar test** from the discordant shots b = `a_only` and c = `b_only`: the continuity-corrected
χ² = (|b − c| − 1)² / (b + c) with 1 degree of freedom, and the exact two-sided binomial p-value.
This treats shots as independent pairs, which is approximate for m > 1.

**Timeout bounds.** If each of the T = solver_timeouts + hard_timeouts shots could go either way,
the LER lies in `[max(0, E − T)/N, min(N, E + T)/N]` (`atomloss analyze timeouts`).

**Merging** (`atomloss merge`, `atomloss.results.merge_results`) adds n, N, E, Q, the counters, the
seconds and the pair statistics, which is exact. It is valid only for disjoint sample streams. The
inputs must be results of the same config up to `[meta]`, `[runtime]`, `[stopping]` and
`sampling.seed`. A point found in several inputs needs a different seed in each, and a point
found in one input is copied.

The estimators recomputed by hand from the d = 5 point of the run above:

<!-- runnable: slow -->
```python
import math

import numpy as np

from atomloss.results import load_result, mcnemar, pair_key, paired_covariance, ratio, wilson_ci

result = load_result("results/docs/repro.json")
pt = result.point(5, 0)  # d = 5, p_index = 0
s = pt.decoders["naive"]
n, m, E, Q = s.patterns, s.m, s.errors, s.sum_sq
N = n * m
p = E / N
s1 = (Q / m**2 - n * p**2) / (n - 1)
var = s1 / n
assert math.isclose(s.ler, p) and math.isclose(s.ler_var, var)

z = 1.959963984540054
n_eff = min(N, p * (1 - p) / var)
center = (p + z**2 / (2 * n_eff)) / (1 + z**2 / n_eff)
half = z * math.sqrt(p * (1 - p) / n_eff + z**2 / (4 * n_eff**2)) / (1 + z**2 / n_eff)
assert np.allclose(s.ci95, (center - half, center + half))
assert np.allclose(s.ci95, wilson_ci(E, N, var, patterns=n))
print(f"n={n} m={m} E={E} Q={Q}: ler={p:.4f} se={math.sqrt(var):.5f} n_eff={n_eff:.0f} "
      f"ci95={s.ci95}")

a, b = pt.decoders["marginal"], pt.decoders["naive"]
pair = pt.paired[pair_key("marginal", "naive")]
r = ratio(a, b, pair)
print(f"marginal/naive = {r.value:.3f} {r.ci95} paired, "
      f"{ratio(a, b).ci95} unpaired; cov = {paired_covariance(a, b, pair):.3g}")
print(mcnemar(pair.a_only, pair.b_only))
```

## Ledger

`.<stem>.ledger.jsonl` holds one JSON object per line, appended as tasks complete and synced to
disk at most every 0.5 s, with one `fsync` per batch of lines. A crash can only leave a partial
last line. Replay ignores it, and the next run truncates it. Every record has `"v": 1` and a type
`"t"`:

| `t` | Fields | Written when |
|---|---|---|
| `header` | `config_hash`, `physics_hash`, `rng_layout` | first line; it must match the config, so `run` refuses a ledger of another config unless given `--force` or `--no-resume` |
| `task` | `pt` = [d, p_index], `p`, `loop`, `block`, `lo`, `hi` (pattern range in the block), `worker`, `sample_s`, `dec` = {label: {`fz`/`fail`, `st`/`sz`, `s`}}, with save_shots also `obs`, `obs_rows` | a worker finished a task. `fz` holds the zlib-compressed failure bits of the shots, or `fail` the raw bits, packed little-endian in replica-major order. `st` lists the non-zero `[position, status]` pairs, or `sz` holds the compressed status array. `s` is the decode seconds. |
| `loop_done` | `pt`, `loop`, `stop` (label → status of the decoders that stopped), `elapsed` | a loop completed and the stopping rule was applied |
| `point_done` | `pt`, `status` | all decoders of the point stopped |
| `point_failed` | `pt`, `error` | a task crashed 3 times, or every decoder of the point failed to prepare |
| `decoder_failed` | `pt`, `loop`, `label`, `error` | one decoder failed; the others continue |
| `point_retry`, `point_reset` | `pt` | `--retry-failed` resumed a failed point, or restarted a point with a failed decoder from scratch |

On resume the task records rebuild every block's failure bits exactly. Complete blocks are added
to the statistics, and `loop_done` records reapply the stopping decisions that were taken, so a
resumed run continues with the same data as an uninterrupted one. Failed points stay failed
unless `--retry-failed` is given. An open ledger holds an exclusive `flock`, so a second
`atomloss run` of the same config is refused (`LedgerLocked`). Readers such as
`atomloss status --ledger` need no lock.

## Per-shot files

With `save_shots` (`--save-shots`), the parent writes one `.npz` file per completed block:
`<stem>.shots/d{d}_p{p_index}_l{loop}_b{block}.npz`. It holds:

| Array | Type | Content |
|---|---|---|
| `obs` | uint8 [O, ceil(S/8)] | true observable flips, packed |
| `pattern` | int64 [S] | loop-wide loss-pattern index of every shot |
| `m`, `n_patterns` | int64 | layout of the block (S = m × n_patterns) |
| `pred_<label>` | uint8 [ceil(S/8)] | decoder prediction, packed |
| `status_<label>` | uint8 [S] | per-shot status code |
| `obs_index_<label>` | int64 | the observable row the decoder predicts |

With `save_syndromes` (`--save-syndromes`), the worker that samples a block also writes
`d{d}_p{p_index}_l{loop}_b{block}.syndromes.npz` with `det` (uint8 [D, ceil(S/8)], every detector),
`herald` (uint8 [M, ceil(S/8)], heralded-lost measurements after herald flips), `obs`, `m` and
`n_patterns`, enough to replay any decoder.

Bits are packed along shots with little-endian bit order: shot s is bit s % 8 of byte s // 8
(`np.packbits(..., bitorder="little")`). Shots are replica-major, so shot s = j n + i is replica j
of pattern i. A shot fails when `pred != obs[obs_index]`; summing the failures over the m replicas
of each pattern gives the k_i of the statistics.

## Sample layout and seeds

`rng_layout = 1` (`atomloss.sim.seeds.RNG_LAYOUT`) defines which samples a config draws. It is part
of the result and of the ledger header, and its number is bumped whenever the mapping changes.

- **Loops.** Loop k of a point has P_k = ceil(loop_shots(k) / m) loss patterns. loop_shots(0) =
  `first_loop_shots`, and loop_shots(k+1) = min(int(loop_shots(k) × growth), `max_loop_shots`),
  truncated so that the point never exceeds `max_shots`.
- **Blocks.** Loop k is split into blocks of B = `block_patterns` patterns: block b covers patterns
  [b B, min((b + 1) B, P_k)).
- **Block seed.**

      block_seed = SeedSequence(seed, spawn_key=(0x51EC, d, hi32(p), lo32(p), k, b))
                     .generate_state(1, uint64)[0]

  `seed` is `[sampling].seed`, hi32/lo32 are the two halves of the IEEE-754 bits of p, and
  0x51EC is `SALT`.
- **Sampling.** The block is
  `LossSampler(circuit, herald_flip, pauli_free=pauli_free_sampling).sample(n_b, m, block_seed)`.
  One `stim.FlipSimulator` seeded with the block seed draws the Bernoulli loss patterns, the
  Pauli frames and the herald flips. Patterns other than BERNOULLI come from
  `default_rng(SeedSequence(seed, spawn_key=(0x51EC, d, hi32(p), lo32(p), k, b, 0)))`.
- **Tuning.** `atomloss tune` samples with the reserved loop index 2³² − 1, so tuning never sees
  the shots of a run.

Every block is therefore a pure function of the physics (`physics_hash`, which includes the seed),
d, p, k, b and the block's pattern count. The per-shot file of block 0 of loop 0 can be reproduced
from scratch:

<!-- runnable: slow -->
```python
import numpy as np

from atomloss.circuits import build_circuit
from atomloss.config import load_config
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss import LossSampler
from atomloss.sim.seeds import block_seed

cfg = load_config("configs/docs/repro.toml")
point = cfg.points()[0]  # d = 3, p_index = 0
shots = np.load("results/docs/repro.shots/d3_p0_l0_b0.npz")
n, m = int(shots["n_patterns"]), int(shots["m"])

bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
seed = block_seed(cfg.sampling.seed, point.d, point.p, 0, 0)
batch = LossSampler(bundle.circuit, point.noise.herald_flip).sample(n, m, seed)
assert np.array_equal(np.packbits(batch.obs_bool().T, axis=1, bitorder="little"), shots["obs"])

decoder = cfg.decoders["naive"]
problem = LossProblem.build(bundle, decoder.detectors, decoder.observable)
pred = prepare_decoder(problem, decoder).open().decode(batch).pred
stored = np.unpackbits(shots["pred_naive"], count=n * m, bitorder="little").astype(bool)
assert np.array_equal(pred, stored)
obs = np.unpackbits(shots["obs"][int(shots["obs_index_naive"])], count=n * m, bitorder="little")
failed = pred != obs.astype(bool)
print(f"block reproduced: {n} patterns x m = {m}, {failed.sum()} naive failures")
print("pattern index of shots 0..3 and n..n+3:", shots["pattern"][:4], shots["pattern"][n : n + 4])
```

## Reproducibility

For a fixed config (`config_hash`) and the same software (the versions recorded in
`provenance.packages`), the sampled shots and every count of a result file are **identical**,
whatever:

- the number of workers, or `--workers physical` / `auto`;
- the task sizes (`chunk_seconds` and the scheduler's adaptive sizing);
- the order in which tasks and points run, and which other configs share a `batch` pool;
- interruptions: a resumed run gives the same file as an uninterrupted one;
- `--points` subsets run separately and then completed.

The three runs at the top of this page check this. Their statistics are equal:

<!-- runnable: slow -->
```python
from atomloss.results import load_result

fresh = load_result("results/docs/repro.json")  # 2 workers, from scratch
resumed = load_result("resumed.json")  # 1 worker for d = 3, then 3 workers resuming
for a, b in zip(fresh.points, resumed.points, strict=True):
    assert a.loop_shots == b.loop_shots and a.paired == b.paired
    for label, stats in a.decoders.items():
        other = b.decoders[label]
        assert (stats.patterns, stats.errors, stats.sum_sq) == (other.patterns, other.errors, other.sum_sq)
print("identical statistics for", len(fresh.points), "points")
```

Stopping happens at loop boundaries, and loop sizes do not depend on the data. A decoder that
stops after loop k has therefore seen exactly the data that a config with only that decoder would
have seen. The same holds for configs that share a `physics_hash` and `[stopping]`: an
Envelope-MLE config and an Average-MLE config with the same seed decode the same shots even in
separate files.

What is *not* bit-reproducible:

- **Timing**: every `seconds` field, `decode_seconds` and the provenance.
- **MILP decoders with time limits.** Gurobi's `TimeLimit` is wall-clock time, so which shots time
  out depends on machine load. Set `work_limit` for a deterministic budget. A different Gurobi
  version or a near-tie between optima can change a prediction.
- **Other software versions or machines.** stim changes its seeded random streams on purpose from
  version to version, and they may differ between CPUs with different SIMD widths (AVX vs SSE).
  The provenance records the versions and the CPU; compare such runs statistically.
- **Changes to the sample layout**: `seed`, `block_patterns`, `shots_per_pattern`,
  `[sampling.patterns]` and any physics field. These select other samples from the same
  distribution.

## rng_layout: the sample layout version

`rng_layout` is the version of the sample layout behind a file's statistics: the mapping from
(config, point, loop, block) to samples ([above](#sample-layout-and-seeds)). The current layout is
1 (`atomloss.sim.seeds.RNG_LAYOUT`). A result file of any other layout cannot be resumed or
merged, since its samples are not those the current layout draws. Such a file still loads,
analyses and plots like any other, with these rules:

- `atomloss run` refuses to continue it (`--force` moves the file aside as `.bak`), and
  `atomloss batch` reports it as stale.
- `atomloss merge` refuses it.
- The analysis puts `rng_layout` into the `series`, so fits never pool results of two layouts.
  Results of one config under two layouts share the `setup`, so they can be compared point by
  point (unpaired). `atomloss status` names the layout of a file whose layout is not the current
  one.
