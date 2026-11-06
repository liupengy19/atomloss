# Command-line reference

`atomloss <command> [options]`. Every command validates its inputs before doing any work, and
`atomloss --help` starts in about 0.1 s: heavy libraries are imported only by the command that
needs them. Examples are written for a uv checkout, `uv run atomloss ...`. In an activated
virtual environment, drop the `uv run`. Without network access, use `uv run --offline`.

The usage blocks on this page are the commands' `--help` output at 100 columns.
`tests/integration/test_docs.py` checks that they are current, and regenerates them with
`ATOMLOSS_UPDATE_DOCS=1 uv run pytest tests/integration/test_docs.py -k usage`.

| Group | Commands |
|---|---|
| Run | [run](#atomloss-run), [batch](#atomloss-batch), [status](#atomloss-status), [merge](#atomloss-merge) |
| Configs | [gen](#atomloss-gen), [info](#atomloss-info), [circuit](#atomloss-circuit), [bench](#atomloss-bench), [tune](#atomloss-tune) |
| Results | [analyze](#atomloss-analyze), [plot](#atomloss-plot) |
| Maintenance | [cache](#atomloss-cache) |

**Exit codes** (all commands):

| Code | Meaning |
|---|---|
| 0 | done |
| 1 | `gen --check`: outputs out of date, or an overwrite was refused |
| 2 | some point (or, for `bench`, some decoder) failed |
| 3 | invalid config, spec, input file or option |
| 130 | interrupted (Ctrl-C); ledgers and result files stay consistent |
| 141 | the reader of stdout went away (e.g. `atomloss status --json \| head`); the output stops quietly |

**Conventions.**

- **Point selection.** `--points d=5,7 p=0:2` selects distances and p indices: `p=0:2` is a
  half-open index slice, `p=1,3` lists indices (negative ones count from the end), and
  `p=0.0103` names a value of `[sweep].p`.
- **Workers.** `--workers N|physical|auto`: `auto` (or 0) means available CPUs − 2, `physical`
  means physical cores − 2.
- **Paths.** Results go to `--results-root` (default `results`) at the config's path relative to
  `--configs-root` (default `configs`). Logs go to `--log-dir` (default `logs`).
- **Selectors** of `analyze` and `plot`: `--select key=value`, where `key` is any record column
  or `meta.tags` entry and `a,b` means either value.
- **Environment.** `ATOMLOSS_CACHE_DIR` moves the decoder preparation cache.
  `ATOMLOSS_PYMATCHING_IN_PLACE=0` makes Envelope-BP build a new PyMatching graph per shot even
  where PyMatching can set edge weights in place (same predictions, slower). atomloss sets
  `OMP/MKL/OPENBLAS/GRB_THREADS=1` so that every worker uses one core.

<!-- usage: atomloss -->
```text
usage: atomloss [-h] COMMAND ...

Atom-loss quantum error correction with stim: loss circuits, fast loss sampling, the loss-aware
decoders of the paper, resumable parallel runs, analysis and figures. Run 'atomloss COMMAND -h'
for the options of a command.

positional arguments:
  COMMAND
    run       Run a config: sample, decode, write results (resumable)
    tune      Tune Envelope-Matching weights (w_time, w_space) per distance
    batch     Run many configs in one worker pool on this machine
    gen       Generate configs and a manifest from declarative experiment specs
    status    Summarise result files (progress, LER, timeouts)
    merge     Merge result files of the same config exactly
    analyze   Analyses: per-round, effective distance, threshold, scaling, compare
    plot      Paper-style figures from result files
    circuit   Export or inspect the circuit of a config point
    info      Describe a config: settings, hashes, points, circuit sizes, decoder costs
    bench     Benchmark the sampler and the decoders of a config on one point
    cache     Inspect or clean the decoder preparation cache

options:
  -h, --help  show this help message and exit
```

## atomloss run

<!-- usage: atomloss run -->
```text
usage: atomloss run [-h] [--workers N|physical] [--points SEL [SEL ...]] [--resume | --no-resume]
                    [--force] [--retry-failed] [--max-shots N] [--max-seconds S] [--save-shots]
                    [--save-syndromes] [--dry-run] [--configs-root DIR] [--results-root DIR]
                    [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}] [--log-dir DIR]
                    CONFIG

Sample and decode every point of CONFIG on this machine and write the result JSON (results/
mirrors configs/). Completed work is kept in a ledger next to the result, so an interrupted run
resumes where it stopped. Exit codes: 0 done, 2 some point failed, 3 config error, 130
interrupted.

positional arguments:
  CONFIG                atomloss/1 TOML config

options:
  -h, --help            show this help message and exit
  --workers N|physical  worker processes: N, 'physical' (physical cores - 2) or 'auto' (CPUs - 2);
                        default: [runtime].workers (0 = auto)
  --points SEL [SEL ...]
                        run a subset of points: d=5,7 and/or p=0:2 (p index slice, half-open),
                        p=1,3 or p=0.0103 (a value of [sweep].p)
  --resume, --no-resume
                        resume from the ledger (default); --no-resume starts fresh (old ledger
                        kept as .bak)
  --force               start fresh, also when the ledger belongs to another config or the result
                        file has another sample layout (rng_layout; both kept as .bak)
  --retry-failed        rerun failed points (they stay failed on resume otherwise; a point with a
                        failed decoder is redone from scratch)
  --max-shots N         override [stopping].max_shots
  --max-seconds S       override [stopping].max_seconds
  --save-shots          also write per-shot data (<stem>.shots/*.npz)
  --save-syndromes      also write the sampled detection events and heralds
                        (<stem>.shots/*.syndromes.npz)
  --dry-run             print the points, circuit sizes and the first loop, then exit
  --configs-root DIR    root of the config tree mirrored under --results-root (default: configs)
  --results-root DIR    root of the result tree (default: results)
  --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        default: [runtime].log_level
  --log-dir DIR         directory of the log file atomloss-<time>-<pid>.log (default: logs)
```

`run` executes one config on a pool of worker processes:

1. It builds every point's circuit and prepares the decoders in the parent process.
2. It forks the workers.
3. It schedules tasks (pattern ranges of RNG blocks, sized to about `chunk_seconds`) until every
   decoder of every point has stopped.

Completed tasks go to the ledger `.<stem>.ledger.jsonl`. The result file is rewritten after loop
boundaries, so `atomloss status` shows progress while the run goes on.

- **Resume.** Rerunning the same command continues from the ledger with identical data. A
  ledger of another config (another `config_hash`) is refused. `--force` or `--no-resume` start
  fresh and keep the old files as `.bak`.
- **Interrupting.** The first Ctrl-C stops dispatching new tasks and waits up to 60 s for the
  running ones. A second Ctrl-C kills the workers. Either way the ledger and result stay valid,
  and the command exits with 130.
- **Failures.** A worker that crashes is respawned and its task retried; after 3 crashes the
  point is marked `failed` and the other points continue. A MILP shot that runs past its
  `hard_timeout` gets its worker killed, and the shot is redone with the Naive Matching
  prediction. Failed points stay failed on resume unless `--retry-failed` is given.
- **Overrides.** `--max-shots` and `--max-seconds` change `[stopping]`, and therefore the
  config's hash: resume such a run with the same overrides. `--workers`, `--save-shots`,
  `--save-syndromes` and `--log-level` override `[runtime]`, which is not hashed.

A run that needs no Gurobi license. This config is used by the examples further down this page:

<!-- runnable: slow -->
```bash
mkdir -p configs/demo
cat > configs/demo/matching.toml <<'EOF'
schema = "atomloss/1"

[meta]
description = "Mid-SWAP memory decoded by the matching decoders (no Gurobi needed)"
tags = { campaign = "demo", composition = "p0.5_l0.5" }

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
p = [0.006, 0.008, 0.01]

[sampling]
seed = 7
block_patterns = 512

[stopping]
min_errors = 30
first_loop_shots = 1000
max_loop_shots = 2000
max_shots = 10000

[decoders.marginal]
type = "marginal_matching"
detectors = ["Z_0"]

[decoders.envelope]
type = "envelope_matching"
detectors = ["Z_0"]
weights = { d3 = [0.1, 0.5], d5 = [0.1, 0.5] }

[decoders.naive]
type = "naive_matching"
detectors = ["Z_0"]
EOF
uv run atomloss run configs/demo/matching.toml --dry-run
uv run atomloss run configs/demo/matching.toml --workers 4      # -> results/demo/matching.json
```

More forms:

```bash
uv run atomloss run CONFIG --points d=5 p=0:2      # only d = 5 at the first two p values
uv run atomloss run CONFIG --workers physical      # one worker per physical core (MILP timing)
uv run atomloss run CONFIG --save-shots            # also per-shot predictions (results-format.md)
uv run atomloss run CONFIG --retry-failed          # rerun points that failed
uv run atomloss run CONFIG --no-resume             # start over, old result kept as .bak
```

## atomloss batch

<!-- usage: atomloss batch -->
```text
usage: atomloss batch [-h] [--workers N|physical] [--max-active-points N] [--points SEL [SEL ...]]
                      [--skip-existing | --no-skip-existing] [--on-stale {error,rerun,skip}]
                      [--retry-failed] [--estimate [SHOTS]] [--configs-root DIR]
                      [--results-root DIR] [--keep-going] [--dry-run]
                      [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}] [--log-dir DIR]
                      INPUT [INPUT ...]

Run every point (or the --points subset) of every listed config on one pool of worker processes,
longest points first. INPUT is a config, a glob ('**' recurses), a directory (all *.toml below) or
a manifest .txt (one path/glob per line, relative to the manifest, '#' comments). Every config is
loaded and checked before anything starts; results go to --results-root mirroring --configs-root,
each with its own resumable ledger. Exit codes: 0 done, 2 some point failed, 3 config error (also
after a --keep-going run that skipped invalid configs), 130 interrupted.

positional arguments:
  INPUT                 config, glob, directory or manifest

options:
  -h, --help            show this help message and exit
  --workers N|physical  worker processes: N, 'physical' (physical cores - 2) or 'auto' (CPUs - 2;
                        default)
  --max-active-points N
                        points with tasks at a time (more only when workers would idle; default
                        64)
  --points SEL [SEL ...]
                        run only these points of every config, as in atomloss run: d=5,7 and/or
                        p=0:2 (p index slice, half-open), p=1,3 or p=0.0103 (p indices and values
                        must exist in every config); configs without such points are skipped, a
                        later run without --points resumes the rest; not with --no-skip-existing
  --skip-existing, --no-skip-existing
                        skip configs whose result is complete and of the same config_hash
                        (default); --no-skip-existing reruns them from scratch (old result and
                        ledger kept as .bak)
  --on-stale {error,rerun,skip}
                        configs whose existing result or ledger has another config_hash (or
                        another sample layout, rng_layout): refuse to start and list them
                        (default), rerun them from scratch, or skip them
  --retry-failed        rerun failed points (a point with a failed decoder is redone from scratch)
  --estimate [SHOTS]    decode SHOTS (default 200) calibration shots per point in the pool and
                        print the estimated core-hours and wall time per config; writes no result
  --configs-root DIR    root of the config tree mirrored under --results-root (default: configs)
  --results-root DIR    root of the result tree (default: results)
  --keep-going          skip invalid configs (with a message) instead of refusing to start
  --dry-run             print what would be done with each config and exit
  --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
  --log-dir DIR         directory of the log file atomloss-<time>-<pid>.log (default: logs)
```

`batch` runs many configs on **one** worker pool, so the long points of one config never leave
workers idle while other configs wait. Each config keeps its own ledger and result file, exactly
as with `run`.

- **Inputs** are configs, globs (`**` recurses), directories (every `*.toml` below), or manifests
  (`.txt`). A manifest has one path, glob or directory per line, relative to the manifest; `#`
  starts a comment. `atomloss gen` writes manifests. Configs found twice are run once.
- **Checks first.** Every config is loaded and validated before anything starts; an invalid one
  stops the batch. `--keep-going` skips it, and the command still exits 3 at the end.
- **Skipping.** A config is *complete* when its result has every point with status `done`,
  `max_shots` or `max_time` and the same `config_hash`. Complete configs are skipped (the
  default `--skip-existing`), and partial ones resume. `--no-skip-existing` reruns them from
  scratch and keeps the old files as `.bak`.
- **Stale results**, whose result or ledger has another `config_hash`, refuse to start by default
  and are listed. So do results of another sample layout (another `rng_layout`), which a run
  cannot continue.
  `--on-stale rerun` reruns them from scratch, and `--on-stale skip` leaves them alone.
- **Scheduling.** At most `--max-active-points` (64) points are active at a time, and an idle
  worker activates one more. Points start longest first, by their estimated remaining
  core-seconds. The estimate is calibrated from each point's first tasks and shared with similar
  waiting points. Every fourth activation goes round-robin over the configs, and up to a quarter
  of the workers first serve configs that have nothing running, so short configs finish early
  too.
- **`--points SEL`** restricts every config to a subset of its points, with the selectors of
  `run` (`d=5,7`, `p=0:2`, ...; a p index or value must exist in every config). Configs without a
  selected point are skipped, and `--dry-run` shows the selected point counts. A later run with
  other selectors, or without `--points`, resumes the same ledgers, so a campaign can run in
  stages, for example the small distances first:
  `atomloss batch manifest.txt --points d=3,5,7 && atomloss batch manifest.txt`. `--points`
  cannot be combined with `--no-skip-existing`, whose rerun from scratch would keep only the
  selected points.
- **`--estimate [SHOTS]`** decodes SHOTS shots per point (default 200) in the pool and prints the
  estimated core-hours and wall time per config. It writes no results and no logs, but it fills
  the decoder preparation cache, which a later run reuses. It prepares every decoder of every
  point, which can itself take a while for large campaigns.

<!-- runnable: slow -->
```bash
sed 's/^seed = 7/seed = 8/' configs/demo/matching.toml > configs/demo/matching_seed8.toml
uv run atomloss run configs/demo/matching_seed8.toml --workers 4 --points d=3 --log-level WARNING
uv run atomloss batch configs/demo --dry-run          # matching: complete, matching_seed8: partial
uv run atomloss batch configs/demo --workers 4 --log-level WARNING   # completes matching_seed8
```

## atomloss status

<!-- usage: atomloss status -->
```text
usage: atomloss status [-h] [--json] [--ledger] [PATH ...]

Per result file and point: status, loops, shots, errors, LER +- SE, solver/hard timeouts, flags
without candidate, unmatched syndromes and decode seconds. PATH is a result JSON, a directory
(searched recursively) or a glob; default: results. Files that are not atomloss results are
skipped when found by a directory or glob. Exit code 3 if a named file cannot be read.

positional arguments:
  PATH        result file, directory or glob

options:
  -h, --help  show this help message and exit
  --json      print JSON instead of tables
  --ledger    also show the loop in progress from the ledger of a running or interrupted run
```

One table per result file with one row per point and decoder. The columns are status, loops,
shots, errors, LER ± SE, timeouts as solver/hard/flag-without-candidate, unmatched syndromes and
decode seconds. The header line of a file of another sample layout names its `rng_layout`.
`--ledger` adds the loop in progress of a running or interrupted run, read from its ledger
without locking it.

<!-- runnable: slow -->
```bash
uv run atomloss status results/demo/matching.json
uv run atomloss status results/demo --ledger
uv run atomloss status --json results/demo/matching.json | python -c 'import json, sys; print(json.load(sys.stdin)[0]["status"])'
```

## atomloss merge

<!-- usage: atomloss merge -->
```text
usage: atomloss merge [-h] -o OUT [--force] RESULT [RESULT ...]

Add up the sufficient statistics of result files whose sample streams are disjoint: the files must
be results of the same config up to meta, runtime, stopping and sampling.seed and of the current
sample layout (rng_layout 1); a point found in several files needs different seeds there (equal
seeds give identical samples). Points found in one file only are copied. Exit code 3 if the files
cannot be merged.

positional arguments:
  RESULT         result JSON files

options:
  -h, --help     show this help message and exit
  -o, --out OUT  merged result
  --force        overwrite an existing OUT
```

`merge` adds the sufficient statistics of result files whose sample streams are disjoint, which
is exact ([results-format.md](results-format.md#estimators)). Typical uses:

- more shots for the same config, run with another `sampling.seed`;
- `--points` subsets of one config run separately, in which case the points are copied.

Results of a sample layout other than the current one (`rng_layout` 1) are refused
([results-format.md](results-format.md#rng_layout-the-sample-layout-version)).

<!-- runnable: slow -->
```bash
uv run atomloss merge results/demo/matching.json results/demo/matching_seed8.json -o merged.json
uv run atomloss status merged.json
```

## atomloss gen

<!-- usage: atomloss gen -->
```text
usage: atomloss gen [-h] [--out-dir DIR] [--check | --list] [--force] SPEC.toml [SPEC.toml ...]

atomloss gen: Generate configs and a manifest from declarative experiment specs.

Each SPEC.toml (schema atomloss.spec/1, see atomloss.config.spec and specs/README.md) expands into
atomloss/1 configs: the Cartesian product of its axes, minus [[exclude]] rules, with [[override]]
rules, lookups into tables and centred p grids applied; optionally combined into multi-decoder
configs. The spec's 'out' and 'manifest' paths are relative to --out-dir. Configs are compared
semantically with existing files: equal files are left alone, missing ones are written
(atomically), and differing ones are only overwritten with --force (they may hold weights written
by 'atomloss tune --write-config'). The manifest lists the configs, one path per line relative to
the manifest's directory.

Exit codes: 0 done (or --check: up to date), 1 --check found differences or an overwrite was
refused, 3 invalid spec or config.

positional arguments:
  SPEC.toml      spec files

options:
  -h, --help     show this help message and exit
  --out-dir DIR  directory the specs' 'out' and 'manifest' paths are relative to (default: .)
  --check        write nothing; exit 1 unless every planned config and manifest exists with the
                 planned content and no unplanned *.toml lies under the specs' output roots
  --list         print the planned config paths and write nothing
  --force        overwrite existing configs that differ from the spec
```

`gen` expands experiment specs (`atomloss.spec/1`, see
[config-reference.md](config-reference.md#experiment-specs-atomlossspec1)) into configs and a
manifest. The paper campaigns are `specs/*.toml`:

<!-- runnable: slow -->
```bash
uv run atomloss gen specs/medium_error_rate.toml --list | head -4
uv run atomloss gen specs/medium_error_rate.toml          # writes configs/medium_error_rate/
uv run atomloss gen specs/medium_error_rate.toml --check  # exit 0: up to date
uv run atomloss batch configs/medium_error_rate/manifest.txt --dry-run | tail -2
```

## atomloss info

<!-- usage: atomloss info -->
```text
usage: atomloss info [-h] [--points SEL [SEL ...]] [--calibrate [N]] [--decoders LABELS]
                     [--workers N|physical] [--no-cache] [--json]
                     CONFIG

Print the normalized settings of CONFIG, its config / physics / decoder hashes, the points with
their circuit sizes, and how each decoder's detector / observable filter resolves at every
distance. --calibrate N times, in this process, sampling, preparing and decoding N shots per point
and decoder, and extrapolates the cost of a run under the [stopping] rule from the error rate seen
on those shots (shot counts marked '>=' are lower bounds: no error was seen).

positional arguments:
  CONFIG                atomloss/1 TOML config

options:
  -h, --help            show this help message and exit
  --points SEL [SEL ...]
                        describe a subset of points: d=5,7 and/or p=0:2 (p index slice, half-
                        open), p=1,3 or p=0.0103 (a value of [sweep].p)
  --calibrate [N]       time N shots per point and decoder (default N: 200) and estimate the cost
                        of the run
  --decoders LABELS     calibrate only these comma-separated decoder labels (default: all)
  --workers N|physical  workers of the wall-time estimate: N, 'physical' or 'auto' (default:
                        [runtime].workers, 0 = auto)
  --no-cache            calibrate without the on-disk preparation cache
  --json                print JSON instead of text
```

`info` shows:

- the normalized settings;
- the config, physics and per-decoder hashes;
- how each decoder's detector and observable filter resolves at every distance;
- the points with their circuit sizes.

`--calibrate [N]` times sampling, preparation and decoding of N shots per point and decoder in
this process. It then applies the loop schedule and stopping rule to the observed error rates and
prints the expected shots and core-hours. A point without errors in its N shots is extrapolated
from 3/N and marked `>=` (a lower bound).

<!-- runnable: slow -->
```bash
uv run atomloss info configs/demo/matching.toml
uv run atomloss info configs/demo/matching.toml --points d=5 --calibrate 200 --decoders marginal,naive
```

## atomloss circuit

<!-- usage: atomloss circuit -->
```text
usage: atomloss circuit [-h] -d D (-p P | --p-index I) [-f FORMAT] [--noiseless] [--strip-loss]
                        [--loss-events IDS] [--decoder LABEL] [--flat-coords | --no-flat-coords]
                        [--spacing S] [--tick T|A:B] [--json] [-o FILE]
                        CONFIG

Build the circuit of point (D, P) of CONFIG and print it (or write it to -o FILE). Formats: stim
(full-precision program text), crumble (a Crumble URL), stim diagrams (timeline / timeslice /
detslice SVG, ...), dem (detector error model: of the loss-free circuit, or with --loss-events the
gauge-tolerant DEM of that loss pattern) and stats (sizes, detectors per tag, loss sites by kind
and qubit role, operations, depth). The circuit shown is the config's loss circuit, optionally
restricted to a decoder's detectors and observable (--decoder), regenerated for a loss pattern
(--loss-events: lost gates removed, lost measurements randomized), without Pauli noise
(--noiseless) or without loss instructions (--strip-loss).

positional arguments:
  CONFIG                atomloss/1 TOML config

options:
  -h, --help            show this help message and exit
  -d, --distance D      code distance (need not be in [sweep].distances)
  -p P                  physical error rate (any valid value; the [noise] multipliers apply)
  --p-index I           index I into [sweep].p (negative from the end)
  -f, --format FORMAT   one of stim, crumble, timeline-svg, timeline-text, timeslice-svg,
                        detslice-svg, detslice-with-ops-svg, matchgraph-svg, matchgraph-3d, dem,
                        stats (default: stim)
  --noiseless           drop the Pauli noise channels (loss stays; add --strip-loss for the ideal
                        circuit)
  --strip-loss          drop the loss instructions (I_ERROR[loss], R[REFILL])
  --loss-events IDS     comma-separated loss ids (flat order of I_ERROR[loss] targets; see
                        --format stats and atomloss.circuits.visualize.loss_sites): the circuit
                        seen by that loss pattern
  --decoder LABEL       keep only the detectors and observable of decoder LABEL ([decoders.LABEL])
  --flat-coords, --no-flat-coords
                        map QUBIT_COORDS(x, y, px, py) to (x + S*px, y + S*py) and DETECTOR(x, y,
                        t, px, py) to (x + S*px, y + S*py, t) (default: on for crumble and
                        diagrams, off otherwise)
  --spacing S           patch spacing S of the flat coordinates (implies --flat-coords; default:
                        largest patch x coordinate + 2)
  --tick T|A:B          diagrams: only TICK T, or TICKs A..B-1 (needed for readable time/det
                        slices)
  --json                stats: print JSON instead of text
  -o, --output FILE     write to FILE (default: stdout)
```

`circuit` builds the circuit of one point. `-d` and `-p` need not be in the sweep, and the
`[noise]` multipliers apply to `-p`. Options:

- `--decoder LABEL` keeps only that decoder's detectors and observable.
- `--noiseless` drops the Pauli noise but keeps the loss instructions. Add `--strip-loss` for
  the ideal circuit.
- `--loss-events 3,17` shows the circuit seen by that loss pattern: the lost atoms' gates are
  removed and their measurements randomized.
- `-f dem` prints the loss-free DEM, or with `--loss-events` the gauge-tolerant DEM of that
  pattern.
- `-f stats` lists the loss sites by kind (reset, gate, idle) and qubit role. Its loss ids are
  the ones `--loss-events` and `FIXED_POSITION` patterns take.

<!-- runnable: slow -->
```bash
uv run atomloss circuit configs/demo/matching.toml -d 3 -p 0.008 -f stats
uv run atomloss circuit configs/demo/matching.toml -d 3 --p-index 0 -f crumble > crumble-url.txt
uv run atomloss circuit configs/demo/matching.toml -d 3 -p 0.008 -f timeline-svg --tick 0:12 -o timeline.svg
uv run atomloss circuit configs/demo/matching.toml -d 3 -p 0.008 --decoder naive -f dem -o naive.dem
head -3 naive.dem
uv run atomloss circuit configs/demo/matching.toml -d 3 -p 0.008 --loss-events 5,40 --noiseless | grep -c ERROR
```

## atomloss bench

<!-- usage: atomloss bench -->
```text
usage: atomloss bench [-h] -d D (-p P | --p-index I) [--shots N] [--decoders LABELS] [--repeat R]
                      [--no-cache] [--json]
                      CONFIG

Time, in this process, the fast loss sampler (shots/s, with the config's shots_per_pattern and
block size; the circuit compile is reported separately) and each decoder on point (D, P): prepare
and open once, then decode every shot on its own --repeat times (ms per shot: mean, p50, p95,
max). Matching decoders are also timed decoding whole blocks, as runs do ('batch' ms per shot).
The decoders' logical error rate and status counts on the benchmark shots are shown as a sanity
check. Exit code 2 when a decoder failed (e.g. no Gurobi license).

positional arguments:
  CONFIG             atomloss/1 TOML config

options:
  -h, --help         show this help message and exit
  -d, --distance D   code distance (need not be in [sweep].distances)
  -p P               physical error rate (any valid value; the [noise] multipliers apply)
  --p-index I        index I into [sweep].p (negative from the end)
  --shots N          shots to sample and decode (default: 1000; rounded up to whole patterns)
  --decoders LABELS  comma-separated decoder labels (default: all decoders of CONFIG)
  --repeat R         timed passes over the shots, for the sampler and every decoder (default: 3;
                     MILP decoders solve shots * R times)
  --no-cache         prepare without the on-disk preparation cache (time the full build)
  --json             print JSON instead of a table
```

`bench` reports the sampler's compile time and shots per second, and per decoder:

- prepare and open seconds;
- milliseconds per shot (mean, p50, p95, max), with every shot decoded on its own;
- the `batch` column for matching decoders: ms per shot when whole blocks are decoded, as runs do;
- LER and status counts.

MILP decoders solve shots × repeat problems, so keep `--shots` small for them.

<!-- runnable: slow -->
```bash
uv run atomloss bench configs/demo/matching.toml -d 3 -p 0.01 --shots 1000 --repeat 1
```

## atomloss tune

<!-- usage: atomloss tune -->
```text
usage: atomloss tune [-h] --decoder LABEL [--points SEL [SEL ...]] [--shots N]
                     [--workers N|physical] [--seed S] [--maxfev N] [--start W_TIME W_SPACE]
                     [--step D_TIME D_SPACE] [--bounds LO HI] [--grid-time W,...]
                     [--grid-space W,...] [--write-config | --values-out FILE | --values-dir DIR]
                     [--configs-root DIR] [--jobs N] [--skip-existing | --no-skip-existing]
                     [--table FILE] [--table-keys TAG,...] [--collect-only] [--dry-run]
                     [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                     INPUT [INPUT ...]

For every selected point (d, p) of a config, sample a fixed set of shots once and run Nelder-Mead
over (w_time, w_space) of the Envelope-Matching decoder LABEL (--start, --step, --bounds, at most
--maxfev evaluations), minimising its logical error rate on those shots. An optional grid prescan
(--grid-time, --grid-space) is evaluated on the same shots first; its best point (or the start, if
better) then starts Nelder-Mead. A point without loss is evaluated once at the start and gives no
weights (they change nothing there). The tuning shots come from a stream that runs never use. The
weights of a distance are the median of the best weights over its searched p. INPUT is a config, a
glob, a directory or a manifest .txt, as for 'atomloss batch'. Without --values-dir, INPUT names
one config, tuned in this process: the result is printed, and written with --write-config or
--values-out. With --values-dir (needed for several configs), each config is tuned by its own
'atomloss tune --values-out' process (--jobs at a time), which writes the values file mirroring
--configs-root and its log next to it. A values file of the same config and settings is resumed
(its tuned points outside --points are kept), or skipped when it is complete; a file that is not a
values file is never overwritten. --table collects the complete values files into one weights
table for the specs. Exit codes: 0 done, 2 some tuning failed or some config has no complete
values file for --table, 3 config error.

positional arguments:
  INPUT                 config, glob, directory or manifest

options:
  -h, --help            show this help message and exit
  --decoder LABEL       label of an envelope_matching decoder of every config ([decoders.LABEL])
  --points SEL [SEL ...]
                        tune a subset of points: d=5,7 and/or p=0:2 (p index slice, half-open),
                        p=1,3 or p=0.0103 (a value of [sweep].p); default: all points
  --shots N             shots per point (default: 20000)
  --workers N|physical  decode processes per config: N, 'physical' or 'auto' (at most 32);
                        default: [runtime].workers (0 = auto) for one config, min(32, CPUs //
                        --jobs) with --values-dir
  --seed S              root seed of the shots (default: [sampling].seed)
  --maxfev N            maximum Nelder-Mead objective evaluations per point (a grid prescan comes
                        on top; default: 100)
  --start W_TIME W_SPACE
                        start point of the search (default: 0.1 0.5)
  --step D_TIME D_SPACE
                        initial simplex: the start and the start moved by D_TIME in w_time and by
                        D_SPACE in w_space (a step past a bound goes the other way; default: 0.1
                        0.1)
  --bounds LO HI        bounds of both weights (default: 0 0.8)
  --grid-time W,...     grid prescan: w_time values (with --grid-space: their grid; alone: at the
                        start's w_space); default: no prescan
  --grid-space W,...    grid prescan: w_space values (alone: at the start's w_time)
  --write-config        write the tuned weights into the decoder's weights table of the config
                        (the file is rewritten in normalized form: comments are lost)
  --values-out FILE     write the tuned weights and per-point results to a values TOML (after
                        every point, so an interrupted tuning resumes)
  --values-dir DIR      tune every config into DIR/<path below --configs-root>.toml, one process
                        per config, logging to the same path with suffix .log
  --configs-root DIR    root of the config tree mirrored under --values-dir (default: configs)
  --jobs N              configs tuned at a time with --values-dir (default: 1)
  --skip-existing, --no-skip-existing
                        skip configs whose values file is complete and of the same config_hash and
                        settings (default); --no-skip-existing tunes them afresh. An incomplete
                        values file of the same config and settings is resumed either way
  --table FILE          after tuning, write the weights table of the configs' complete values
                        files to FILE (needs --table-keys and --values-dir or --values-out)
  --table-keys TAG,...  meta.tags names that key the tables of --table, outermost first (e.g.
                        search,variant,composition)
  --collect-only        tune nothing: only write --table from the existing values files
  --dry-run             print what would be done with each config and exit
  --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        default: INFO
```

`tune` fits the two weights (w_time, w_space) of an Envelope-Matching decoder. For every
selected point it samples one fixed set of shots, using a reserved seed stream that runs never
use, and runs Nelder–Mead on the logical error rate. By default the search starts at (0.1, 0.5)
with the initial simplex (0.1, 0.5), (0.2, 0.5), (0.1, 0.6) inside the bounds [0, 0.8].
`--start`, `--step` (the simplex is the start and the start moved by the step along each
weight) and `--bounds` change that. With `--grid-time` and/or `--grid-space`, a grid prescan
comes first: every (w_time, w_space) of the grid is evaluated on the same shots after the start
point (an axis that is left out takes the start's value), and the best of these points (the
earliest on ties) starts Nelder–Mead, with the simplex moved along. `--maxfev` bounds the
Nelder–Mead evaluations; the grid comes on top, and every evaluation is in the trace. The
weights of a distance are the median of the best weights over its searched p values. They are
written into the config (`--write-config`, which rewrites the file in normalized form and
changes its hash) or into a values file (`--values-out`). A point without loss channels is not
searched: the weights change nothing there, so the start point is evaluated once, noted
`no loss: weights have no effect`, and gives no weights. A config without loss therefore keeps an
empty `weights` table, and its hash stays the same.

<!-- runnable: slow -->
```bash
uv run atomloss tune configs/demo/matching.toml --decoder envelope --points d=3 p=2 --shots 4000 --maxfev 10 --workers 4 --values-out tuned.toml
grep -A 3 '^\[weights\]' tuned.toml
```

The values file (schema `atomloss.tune/1`) records the config's `config_hash` and `meta.tags`,
the `settings` (shots, seed, `maxfev` and the Nelder–Mead method: `x0`, `initial_simplex`,
`bounds`, `adaptive`, and the `grid` if there is one), whether the tuning is `complete`, and
every tuned point with its evaluation trace. It is rewritten after every point.
A rerun with the same config and settings resumes an incomplete file and skips a complete one
that holds the selected points (`--no-skip-existing` tunes afresh). Tuned points outside
`--points` stay in the file, so a tuning split by `--points` over several runs adds up;
`complete` then means that the last run tuned every point it selected. A values file of another
config or other settings is tuned afresh and overwritten. Any other existing file at a values
path or at `--table`, and in particular an input config, is never overwritten: it is a config
error (exit 3).

**Many configs.** Tuning several configs (INPUTs, a directory, a manifest) needs `--values-dir`.
Every config gets the values file `DIR/<path below --configs-root>.toml` and is tuned by its own
`atomloss tune --values-out` process, `--jobs` at a time with `min(32, CPUs // jobs)` decode
workers each unless `--workers` is given; the process log is written next to the values file
(`.log`). Every config is loaded and checked before the first process starts. `--table FILE
--table-keys TAG,...` then collects the complete values files into one **weights table**
(schema `atomloss.weights/1`): one table per config, keyed by the values of the listed
`meta.tags` of the config, with one
`d<d> = { w_time, w_space, p, shots, errors, start_errors, evaluations }` entry per distance
with weights (none for a distance without loss). The table is sorted, so equal values files give
an equal file. `--collect-only` writes the table from existing values files without tuning;
configs without a complete values file of their current `config_hash` are listed and left out
(exit 2). Specs read the table with an `optional` per-distance lookup ([config-reference.md](config-reference.md#lookups-and-grids)):

```bash
M=configs/envelope_matching_tuning/manifest.txt
uv run atomloss tune $M --decoder envelope_matching --values-dir results/tuning --jobs 4 --dry-run
uv run atomloss tune $M --decoder envelope_matching --values-dir results/tuning --jobs 4 \
    --table specs/tables/envelope_matching_weights.toml --table-keys search,variant,composition
```

## atomloss analyze

<!-- usage: atomloss analyze -->
```text
usage: atomloss analyze [-h] ANALYSIS ...

atomloss analyze: Per-round rates, effective distance, thresholds, scaling, comparisons.

Loads result files (see atomloss.analysis.dataset), keeps the records matching every --select,
groups them (--by; default per analysis, normally by 'series': one config family, merged across
files such as a separate _d9 run) and prints one table row per group. --out writes the full rows
as .csv, .toml or .json.

  per-round           per-round rate of every record (rounds from the result, fold P > 1/2)
  effective-distance  slope of ln(eps) vs ln(p) per series and distance (WLS or binomial GLM)
  threshold           scaling-collapse fit eps = a + b x + c x^2, x = (p - pc) d^(1/nu)
  crossing            pairwise crossings of the ln(eps) vs ln(p) curves of two distances
  distance-scaling    ln(eps) = alpha + beta d per p, Lambda = exp(-2 beta)
  compare             ratio of two decoders (paired errors when they decoded the same shots)
  timeouts            LER bounds from timed-out shots

Selectors: --select key=value (any record column or meta tag; 'a,b' means either; numbers and
true/false are parsed), e.g. --select campaign=near_threshold --select d=5,7.

positional arguments:
  ANALYSIS
    per-round           per-round rate of every record
    effective-distance  slope of ln(eps) against ln(p) per series and distance
    threshold           scaling-collapse threshold fit per series
    crossing            pairwise curve crossings per series
    distance-scaling    ln(eps) = alpha + beta d per series and p; Lambda = exp(-2 beta)
    compare             error-rate ratio of two decoder selections
    timeouts            LER bounds from timed-out shots

options:
  -h, --help            show this help message and exit
```

`analyze` loads result files with `atomloss.analysis.load_results`. It keeps the records
matching every `--select`, groups them, and prints one table row per group. Columns that are
equal in every row move to a header line. `--out` writes the full rows as `.csv`, `.toml` or
`.json`. The default group is the *series*: one physical setup and decoder, merged across files
such as a separate `_d9` run (results of another sample layout, `rng_layout`, form a series of
their own). Per-round rates always use each point's own round count. Input errors exit with
code 3.

<!-- runnable: slow -->
```bash
R=results/demo/matching.json
uv run atomloss analyze per-round --results $R --select decoder=naive --out per_round.csv
uv run atomloss analyze effective-distance --results $R
uv run atomloss analyze distance-scaling --results $R --select decoder=envelope,naive
uv run atomloss analyze compare --results $R --a envelope --b naive
uv run atomloss analyze timeouts --results $R --all | head -4
```

On the results of a campaign, here the near-threshold Envelope-MLE Mid-SWAP runs:

```bash
uv run atomloss analyze threshold --results 'results/near_threshold/envelope_mle/mid_swap/*.json' --select composition=p0.0_l1.0,p0.5_l0.5,p1.0_l0.0 --bootstrap 50
uv run atomloss analyze crossing --results 'results/near_threshold/envelope_mle/mid_swap/p0.5_l0.5*.json' --pairs 5,7 7,9 --bootstrap 50
```

### atomloss analyze per-round

<!-- usage: atomloss analyze per-round -->
```text
usage: atomloss analyze per-round [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] [--out FILE]

per-round rate of every record

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
```

The per-round rate is ε = (1 − (1 − 2P')^(1/R)) / 2, with P' = min(P, 1 − P) and R the point's
rounds. Its error comes from the delta method, and its interval is the Wilson interval with
mapped endpoints.

### atomloss analyze effective-distance

<!-- usage: atomloss analyze effective-distance -->
```text
usage: atomloss analyze effective-distance [-h] --results GLOB [GLOB ...] [--select KEY=VALUE]
                                           [--out FILE] [--by KEY] [--method {wls,glm}]
                                           [--min-errors N] [--mean-over-d]

slope of ln(eps) against ln(p) per series and distance

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --by KEY              group by column KEY (repeatable; default depends on the analysis)
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
  --mean-over-d         average slope/d over the distances of each group (the relative distance)
```

The slope of ln ε against ln p at each distance. `wls` is a weighted least-squares fit on points
with at least `--min-errors` errors. `glm` is a binomial GLM that also uses points with few or no
errors. Errors are scaled by max(1, χ²/dof). `--mean-over-d` averages slope / d over the
distances, which is the "relative distance".

### atomloss analyze threshold

<!-- usage: atomloss analyze threshold -->
```text
usage: atomloss analyze threshold [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] [--out FILE]
                                  [--by KEY] [--bootstrap N] [--seed SEED] [--min-errors N]
                                  [--distances D,D,...] [--jobs N]

scaling-collapse threshold fit per series

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --by KEY              group by column KEY (repeatable; default depends on the analysis)
  --bootstrap N         default: 200
  --seed SEED           bootstrap seed (default: 0)
  --min-errors N        leave out points with fewer errors (default: 1)
  --distances D,D,...   fit only these distances
  --jobs N              fit groups in N worker processes (default: 1; results do not depend on N)
```

Finite-size scaling collapse of the per-round rates: ε = a + b x + c x² with
x = (p − p_c) d^(1/ν). The fit scans (p_c, ν) on a profile grid, refines with bounded least
squares, and gets the p_c interval from a parametric bootstrap. Fits with p_c or ν on a bound
are flagged. `--jobs` fits groups in parallel with identical results.

### atomloss analyze crossing

<!-- usage: atomloss analyze crossing -->
```text
usage: atomloss analyze crossing [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] [--out FILE]
                                 [--by KEY] [--bootstrap N] [--seed SEED] [--min-errors N]
                                 [--pairs D1,D2 [D1,D2 ...]]

pairwise curve crossings per series

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --by KEY              group by column KEY (repeatable; default depends on the analysis)
  --bootstrap N         default: 200
  --seed SEED           bootstrap seed (default: 0)
  --min-errors N        leave out points with fewer errors (default: 1)
  --pairs D1,D2 [D1,D2 ...]
                        distance pairs (default: consecutive distances of each group)
```

Crossing points of the ln ε against ln p curves of two distances, from the piecewise-linear
interpolant. The median root is used when the curves cross several times. There is no
extrapolation outside the shared p range, so data without a crossing give no value.

### atomloss analyze distance-scaling

<!-- usage: atomloss analyze distance-scaling -->
```text
usage: atomloss analyze distance-scaling [-h] --results GLOB [GLOB ...] [--select KEY=VALUE]
                                         [--out FILE] [--by KEY] [--method {wls,glm}]
                                         [--min-errors N]

ln(eps) = alpha + beta d per series and p; Lambda = exp(-2 beta)

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --by KEY              group by column KEY (repeatable; default depends on the analysis)
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
```

At each p, a fit of ln ε = α + β d, giving the suppression factor Λ = ε_d / ε_{d+2} = exp(−2β)
with its error and interval.

### atomloss analyze compare

<!-- usage: atomloss analyze compare -->
```text
usage: atomloss analyze compare [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] [--out FILE]
                                --a SEL [SEL ...] --b SEL [SEL ...] [--on KEY] [--per-round]

error-rate ratio of two decoder selections

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --a SEL [SEL ...]     decoder label, or KEY=VALUE criteria, of the numerator
  --b SEL [SEL ...]     the denominator
  --on KEY              columns that must match (repeatable; default: setup, d, p)
  --per-round           ratio of per-round rates
```

Ratio of two selections, each given as a decoder label or `KEY=VALUE` criteria, matched `--on`
setup, d and p. When both decoders decoded the same shots (one result file), the interval uses
the paired covariance, and McNemar's test is reported.

### atomloss analyze timeouts

<!-- usage: atomloss analyze timeouts -->
```text
usage: atomloss analyze timeouts [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] [--out FILE]
                                 [--all]

LER bounds from timed-out shots

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  --out FILE            also write the rows to FILE (.csv/.toml/.json)
  --all                 also list records without timeouts
```

LER bounds `[max(0, E − T)/N, min(N, E + T)/N]` for T timed-out shots, solver plus hard
timeouts.

## atomloss plot

<!-- usage: atomloss plot -->
```text
usage: atomloss plot [-h] KIND ...

atomloss plot: Paper-style figures from result files.

Loads result files, keeps the records matching every --select and draws one figure
(atomloss.plotting) to -o FIG (.pdf, .png, .svg, ...).
Colours follow the decoder, markers the code; error bars are 95 % intervals.

  ler                       logical error rate against p, one curve per distance (per series)
  per-round                 the same for per-round rates, with effective-distance fits
  threshold-vs-composition  collapse threshold p_c of every series against the loss contribution
  collapse                  per-round rates and their scaling collapse with the fitted p_c
  effective-distance        d_eff against the loss contribution (--x composition, per --d),
                            against d (--x distance) or mean d_eff/d (--x relative)
  distance-scaling          per-round rates against d with ln(eps) = alpha + beta d, Lambda
  compare                   error-rate ratio of two decoder selections
  cube                      configuration cube (decoder x schedule x order/boundary) at one point
  square                    its decoder x schedule face
  panels                    effective distance of the two order/boundary settings, 2 x 2 grid

Selectors: --select key=value (any record column or meta tag; 'a,b' means either), e.g.
--select campaign=near_threshold --select decoder_type=envelope_mle,average_mle.

positional arguments:
  KIND
    ler                 logical error rate against p per distance
    per-round           per-round rate against p per distance, with effective-distance fits
    threshold-vs-composition
                        collapse threshold against the loss contribution
    collapse            scaling-collapse plot of the threshold fit
    effective-distance  effective distance against composition or distance
    distance-scaling    per-round rate against d, with Lambda
    compare             error-rate ratio of two decoder selections
    cube                configuration cube with edge ratios
    square              decoder x schedule square with edge ratios
    panels              effective distance of the order/boundary settings in a 2 x 2 grid

options:
  -h, --help            show this help message and exit
```

Every kind writes one figure file; the suffix of `-o` sets the format. Matplotlib is needed (the
`plot` extra). `--style paper` uses the paper style: SciencePlots if installed, with a built-in
fallback. Colours mark the decoder and markers the code, and error bars are 95 % intervals. The
scripts in `figures/` build the complete paper figures from the same functions
([figures/README.md](../figures/README.md)).

<!-- runnable: slow -->
```bash
R=results/demo/matching.json
uv run atomloss plot ler --results $R --select decoder=marginal,naive -o ler.png
uv run atomloss plot per-round --results $R -o per-round.pdf --style paper
uv run atomloss plot compare --results $R --a envelope --b naive -o ratio.svg
```

On the results of the `near_threshold` and `configuration_cube` campaigns:

```bash
uv run atomloss plot threshold-vs-composition --results 'results/near_threshold/envelope_mle/*/*.json' --select decoder_type=envelope_mle --bootstrap 20 --jobs 4 -o thresholds.png --table thresholds.toml
uv run atomloss plot cube --results results/configuration_cube --d 9 --p 0.02 -o cube.png
```

### atomloss plot ler

<!-- usage: atomloss plot ler -->
```text
usage: atomloss plot ler [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                         [--style {paper,default}] [--dpi DPI] [--title TITLE]
                         [--method {wls,glm}] [--min-errors N] [--by KEY] [--no-fit]

logical error rate against p per distance

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
  --by KEY              panel per value (series)
  --no-fit              no effective-distance fits
```

### atomloss plot per-round

<!-- usage: atomloss plot per-round -->
```text
usage: atomloss plot per-round [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                               [--style {paper,default}] [--dpi DPI] [--title TITLE]
                               [--method {wls,glm}] [--min-errors N] [--by KEY] [--no-fit]

per-round rate against p per distance, with effective-distance fits

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
  --by KEY              panel per value (series)
  --no-fit              no effective-distance fits
```

### atomloss plot threshold-vs-composition

<!-- usage: atomloss plot threshold-vs-composition -->
```text
usage: atomloss plot threshold-vs-composition [-h] --results GLOB [GLOB ...] [--select KEY=VALUE]
                                              -o FIG [--style {paper,default}] [--dpi DPI]
                                              [--title TITLE] [--distances D,D,...]
                                              [--bootstrap N] [--seed SEED] [--min-errors N]
                                              [--jobs N] [--table FILE]

collapse threshold against the loss contribution

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --distances D,D,...   fit only these
  --bootstrap N         default: 200
  --seed SEED           bootstrap seed (default: 0)
  --min-errors N        default: 1 (as analyze)
  --jobs N              fit in N processes
  --table FILE          also write the fits (.toml: atomloss.thresholds/1 lookup table; .csv,
                        .json: rows)
```

`--table x.toml` writes the fits in the `atomloss.thresholds/1` layout that `gen` specs read
through `[tables]`; `.csv` and `.json` give flat rows.

### atomloss plot collapse

<!-- usage: atomloss plot collapse -->
```text
usage: atomloss plot collapse [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                              [--style {paper,default}] [--dpi DPI] [--title TITLE]
                              [--distances D,D,...] [--bootstrap N] [--seed SEED] [--min-errors N]

scaling-collapse plot of the threshold fit

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --distances D,D,...   fit only these
  --bootstrap N         default: 200
  --seed SEED           bootstrap seed (default: 0)
  --min-errors N        default: 1 (as analyze)
```

### atomloss plot effective-distance

<!-- usage: atomloss plot effective-distance -->
```text
usage: atomloss plot effective-distance [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                                        [--style {paper,default}] [--dpi DPI] [--title TITLE]
                                        [--method {wls,glm}] [--min-errors N]
                                        [--x {composition,distance,relative}] [--d D,D,...]
                                        [--composition COMPOSITION] [--distances D,D,...]

effective distance against composition or distance

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
  --x {composition,distance,relative}
                        x axis (default: composition)
  --d D,D,...           --x composition: distances
  --composition COMPOSITION
                        --x distance: composition (pX_lY)
  --distances D,D,...   --x relative: average over these
```

### atomloss plot distance-scaling

<!-- usage: atomloss plot distance-scaling -->
```text
usage: atomloss plot distance-scaling [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                                      [--style {paper,default}] [--dpi DPI] [--title TITLE]
                                      [--method {wls,glm}] [--min-errors N]
                                      [--ratio-a K=V [K=V ...]] [--ratio-b K=V [K=V ...]]

per-round rate against d, with Lambda

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --method {wls,glm}    default: wls
  --min-errors N        leave out points with fewer errors (default: 10 for wls, 0 for glm)
  --ratio-a K=V [K=V ...]
                        arrow from
  --ratio-b K=V [K=V ...]
                        arrow to
```

### atomloss plot compare

<!-- usage: atomloss plot compare -->
```text
usage: atomloss plot compare [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                             [--style {paper,default}] [--dpi DPI] [--title TITLE]
                             --a SEL [SEL ...] --b SEL [SEL ...] [--on KEY] [--per-round]
                             [--x {p,composition}] [--d D,D,...] [--p-index P_INDEX]

error-rate ratio of two decoder selections

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --a SEL [SEL ...]     numerator selection
  --b SEL [SEL ...]     denominator selection
  --on KEY              match columns (setup, d, p)
  --per-round           ratio of per-round rates
  --x {p,composition}   default: p
  --d D,D,...           only these distances
  --p-index P_INDEX     --x composition: grid point
```

### atomloss plot cube

<!-- usage: atomloss plot cube -->
```text
usage: atomloss plot cube [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                          [--style {paper,default}] [--dpi DPI] [--title TITLE] --d D [--p P |
                          --p-index P_INDEX] [--per-round]

configuration cube with edge ratios

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --d D                 code distance
  --p P                 physical error rate
  --p-index P_INDEX     index into the p grid
  --per-round           per-round rates
```

The paper's eight configurations are the vertices of a cube with three binary axes, each from
baseline to improved setting:

- decoder: Average-MLE → Envelope-MLE;
- schedule;
- CNOT order or boundary.

The edges show rate ratios with 95 % intervals.

### atomloss plot square

<!-- usage: atomloss plot square -->
```text
usage: atomloss plot square [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                            [--style {paper,default}] [--dpi DPI] [--title TITLE] --d D [--p P |
                            --p-index P_INDEX] [--per-round] [--protocol {0,1}]

decoder x schedule square with edge ratios

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --d D                 code distance
  --p P                 physical error rate
  --p-index P_INDEX     index into the p grid
  --per-round           per-round rates
  --protocol {0,1}      0: Meteor, 1: N0/N3 (default)
```

### atomloss plot panels

<!-- usage: atomloss plot panels -->
```text
usage: atomloss plot panels [-h] --results GLOB [GLOB ...] [--select KEY=VALUE] -o FIG
                            [--style {paper,default}] [--dpi DPI] [--title TITLE]
                            [--kind {all-loss,relative}] [--composition COMPOSITION]
                            [--distances D,D,...]

effective distance of the order/boundary settings in a 2 x 2 grid

options:
  -h, --help            show this help message and exit
  --results GLOB [GLOB ...]
                        result files, directories or glob patterns ('**' recursive)
  --select KEY=VALUE    keep records whose column KEY equals VALUE ('a,b': either); repeatable
  -o, --output FIG      figure file (.pdf, .png, .svg, ...)
  --style {paper,default}
                        default: default
  --dpi DPI             raster resolution
  --title TITLE         figure title
  --kind {all-loss,relative}
                        default: all-loss
  --composition COMPOSITION
                        all-loss: composition
  --distances D,D,...   relative: average
```

## atomloss cache

<!-- usage: atomloss cache -->
```text
usage: atomloss cache [-h] [--root DIR] ACTION ...

The preparation cache holds expensive decoder precomputations (e.g. Remove Gates event rows) under
<root>/prep/<kind>/, root = $ATOMLOSS_CACHE_DIR, else $XDG_CACHE_HOME/atomloss, else
~/.cache/atomloss. Removing entries is always safe: they are rebuilt on demand. Products that a
process is building are kept (their lock is held), and symlinks are never followed.

positional arguments:
  ACTION
    ls        sizes and ages per kind
    gc        remove entries not used for some time
    clear     remove every entry

options:
  -h, --help  show this help message and exit
  --root DIR  cache root (default: $ATOMLOSS_CACHE_DIR or ~/.cache/atomloss)
```

The cache holds expensive decoder precomputations: the per-event Remove Gates DEMs of
Envelope-MLE, Average-MLE and Envelope-Matching. Each entry is keyed by content: the
full-precision circuit text and the decoder parameters. The cache is always safe to clean. An
entry that a process is building right now is kept, symlinks are never followed, and missing
entries are rebuilt on demand.

<!-- runnable: slow -->
```bash
uv run atomloss cache ls
uv run atomloss cache gc --older-than 30d --dry-run
```

### atomloss cache ls

<!-- usage: atomloss cache ls -->
```text
usage: atomloss cache ls [-h] [--kind K] [-l]

Sizes per kind.

options:
  -h, --help  show this help message and exit
  --kind K    only kind K
  -l, --long  also list every file
```

### atomloss cache gc

<!-- usage: atomloss cache gc -->
```text
usage: atomloss cache gc [-h] [--older-than AGE] [--kind K] [--dry-run] [-v]

Remove products not loaded or written for --older-than (with their lock files), and temporary and
orphan lock files left by interrupted builds (older than an hour).

options:
  -h, --help        show this help message and exit
  --older-than AGE  age like 30d, 12h, 90m, 45s or 2w (default: 30d)
  --kind K          only kind K
  --dry-run         show what would be removed
  -v, --verbose     list every file
```

### atomloss cache clear

<!-- usage: atomloss cache clear -->
```text
usage: atomloss cache clear [-h] [--kind K] [--dry-run] [-v]

Remove every product (and leftovers of interrupted builds older than an hour).

options:
  -h, --help     show this help message and exit
  --kind K       only kind K
  --dry-run      show what would be removed
  -v, --verbose  list every file
```
