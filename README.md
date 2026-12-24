# atomloss

atomloss simulates quantum error correction with atom loss on neutral-atom surface codes. It is
built on [Stim](https://github.com/quantumlib/Stim).

For **Belief-Matching with Pauli Envelopes for Atom-Loss Decoding on Surface Codes**,
start with the [reproduction guide](docs/belief-matching.md), the
[experiment configurations](configs/belief_matching/) and the
[per-point data](benchmarks/belief_matching/). The core dependencies support
BMPE and its matching baselines through distance 13 on memory and transversal
CNOT. Only new MILP solves require Gurobi. The
[optional PyMatching patch](#optional-pymatching-patch) accelerates BMPE
by updating edge weights and observable flips in place.

The [earlier simulation campaigns](#reproducing-the-paper) have their own results,
figure scripts and Envelope-Matching weight searches.

The simulator has four parts.

- **Circuits.** Memory, transversal-CNOT and teleportation experiments on the shuttling schedules
  Rotated, Swap, Mid-SWAP, Meteor, Meteor-Swap and Toric Mid-SWAP. Pauli noise and atom loss are
  scaled by one physical error rate p. A lost atom drops out of every gate until it is measured,
  and its loss is heralded at that measurement.
- **Sampling.** A fast loss sampler runs one stim frame simulation for all shots and keeps the
  loss state as bit masks.
- **Decoding.** Six decoder families share a common interface.

  | Decoder | Config `type` | How it decodes | Needs |
  |---|---|---|---|
  | Envelope-MLE | `envelope_mle` | Joint MILP over the Pauli errors and the loss patterns that each heralded measurement's envelope can produce. The envelope is `"pauli"` (Pauli Envelope) or `"remove_gates"` (Remove Gates). | Gurobi |
  | Average-MLE | `average_mle` | Minimum-weight MILP on the detector error model averaged over the candidate loss events of each heralded measurement. | Gurobi |
  | Envelope-Matching | `envelope_matching` | Matching with configurable time-like and space-like weights. The Belief-Matching campaign sets the measurement’s own flip weight to zero. | — |
  | Marginal-Matching | `marginal_matching` | Matching with the marginal loss edges of each heralded measurement. | — |
  | Naive Matching | `naive_matching` | Loss-unaware matching on the loss-free model (the baseline). | — |
  | Envelope-BP | `envelope_bp` | Belief propagation on the detector error model followed by matching with posterior weights. BMPE uses one exactly-one factor per heralded measurement. Independent-Prior disables this constraint. | — |

- **Running and analysis.** Runs are resumable and parallel on one machine. Every block of shots
  has its own seed, so results do not depend on the number of workers, on how the work is split
  into tasks, or on interruptions. Results are exact sufficient statistics, and the analysis and
  plotting code produces the paper figures.

A config may list several decoders. They all decode the same sampled shots, so comparisons
between decoders are paired shot by shot, and each decoder stops on its own error count.

## Install

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13 (pinned in `.python-version`).

```bash
uv sync --all-extras            # everything: core, gurobi, plot, notebook extras and dev tools
uv sync --extra gurobi --extra plot   # or only the extras you need
uv run atomloss --help
```

| Extra | Installs | Needed for |
|---|---|---|
| (core) | numpy, scipy, stim, pymatching, numba, tomli-w | circuits, sampling, the matching decoders and Envelope-BP (numba kernels), runs, analysis |
| `gurobi` | gurobipy | Envelope-MLE and Average-MLE |
| `plot` | matplotlib, scienceplots | `atomloss plot` and `figures/` |
| `notebook` | ipykernel, ipywidgets | Jupyter notebooks |

The MILP decoders also need a working Gurobi license, which gurobipy finds the usual way (for
example through `GRB_LICENSE_FILE`). Without one, run configs that use only the matching
decoders; [docs/cli.md](docs/cli.md#atomloss-run) has an example. On a machine without network
access, use `uv sync --offline` and `uv run --offline` once the uv cache holds the wheels.

## Belief-Matching experiments

The MILP baseline uses a **0.1% relative objective gap** (`MIPGap = 0.001`)
across 30 fixed settings and 15 higher-error-rate memory settings.
The [benchmark data](benchmarks/belief_matching/) include 4,047,456 paired shots,
the [comparison with the previous 1% run](benchmarks/belief_matching/milp_gap.csv)
and [single-core MILP timings at d = 5](benchmarks/belief_matching/milp_timings.csv).

To inspect the results without a solver license, run these commands from the
repository root. The first prints the pooled BMPE and MILP results at fixed
operating points through d = 13 for memory and d = 11 for CNOT. The second
prints the Independent-Prior CNOT entries as whole-circuit error percentages.

<!-- runnable -->
```bash
uv run --locked python tools/belief_matching.py --comparator milp --pooled
uv run --locked python tools/belief_matching.py --circuit transversal --comparator ip --d 11 13 --block
```

The [reproduction guide](docs/belief-matching.md) explains how to simulate a
point, replay saved shots, recover the error-rate sweeps and measure decoding
time. The [benchmark notes](benchmarks/belief_matching/README.md) describe
the paired counts, uncertainty estimates and timing data.

### Optional PyMatching patch

The default installation uses PyMatching 2.4.0 and rebuilds the matching
graph for each active syndrome. The [patch](patches/pymatching/pymatching-2.4.0.patch)
adds `Matching.set_edge_weights(weights, observables)` so BMPE can reuse a
single-observable graph. Both paths use the same decoder settings.

On Linux with Git and a C++20 compiler, build the wheel and install it in a
separate environment. The last command checks the installation and exercises
the graph updates against freshly built graphs.

```bash
uv run --script tools/build_pymatching.py
UV_PROJECT_ENVIRONMENT=scratch/venv-inplace uv sync --locked
py=scratch/venv-inplace/bin/python
uv pip install --python "$py" --no-deps --reinstall scratch/wheels/pymatching-2.4.0+atomloss.1-*.whl
"$py" -c 'import pymatching as pm; assert hasattr(pm.Matching, "set_edge_weights"); print(pm.__version__)'
"$py" -m pytest -n0 -q tests/unit/test_pymatching_patch.py tests/unit/test_envelope_bp_matcher.py
```

Use `"$py"` or `scratch/venv-inplace/bin/atomloss` directly for the patched
build. Set `ATOMLOSS_PYMATCHING_IN_PLACE=0` to force graph reconstruction.
See [the build and timing guide](patches/pymatching/README.md) for the API
limits and a command to compare predictions and runtimes on identical shots.

In the [24-point comparison](benchmarks/belief_matching/backend_timings.csv),
both paths agreed on every prediction. The median speedup for the full BMPE
decoder was **1.41× on memory** and **1.29× on CNOT**. This patch reimplements
the interface used by an earlier local build. The
[archived BMPE timings](benchmarks/belief_matching/timings.csv) come from that
earlier build.

## Quickstart (5 minutes)

[`configs/examples/quick.toml`](configs/examples/quick.toml) is a small config:

- d = 3 Mid-SWAP memory with alternating CNOT orders;
- two values of p;
- half Pauli and half loss noise;
- two decoders, Naive Matching and Envelope-MLE.

Inspect it first; none of these commands runs a simulation:

<!-- runnable -->
```bash
uv run atomloss info configs/examples/quick.toml                 # settings, hashes, points, sizes
uv run atomloss circuit configs/examples/quick.toml -d 3 -p 0.01 -f stats
uv run atomloss circuit configs/examples/quick.toml -d 3 -p 0.01 -f crumble   # Crumble URL
uv run atomloss run configs/examples/quick.toml --dry-run      # what a run would do
```

Then run it, check the result and plot it. This takes about 10 s on the 4 workers set in the
config's `[runtime]` table:

<!-- runnable: gurobi -->
```bash
uv run atomloss run configs/examples/quick.toml
uv run atomloss status results/examples/quick.json
uv run atomloss plot ler --results results/examples/quick.json -o quick-ler.png
uv run atomloss analyze compare --results results/examples/quick.json --a mle --b naive
```

The run writes:

- `results/examples/quick.json`. The `results/` tree mirrors `configs/`.
- A resume ledger, `results/examples/.quick.ledger.jsonl`. Interrupt the run with Ctrl-C and
  run the same command again: it continues where it stopped, with identical data.
- A log file in `logs/`.

`status` prints one row per point and decoder:

```text
results/examples/quick.json: done, 2 points (2 done), config sha256:0d1f44378a5b, updated ...
  d  p_index      p  status  loops  decoder  shots  errors     LER        SE  timeouts s/h/f  unmatched  decode_s
  3        0  0.005    done      1    naive   2000      85  0.0425  0.004512           0/0/0          0   0.00974
                                        mle   2000      52   0.026  0.003559           0/0/0          0     12.54
  3        1   0.01    done      1    naive   2000     333  0.1665  0.008332           0/0/0          0  0.003966
                                        mle   2000     167  0.0835  0.006187           0/0/0          0     17.88
```

The same data from Python:

<!-- runnable: gurobi -->
```python
from atomloss import analysis as qa

ds = qa.load_results("results/examples/quick.json")
for rec in ds.select(decoder="mle"):
    print(rec.d, rec.p, rec.E, rec.N, f"{rec.ler:.4f} +- {rec.se:.4f}")
pr = qa.per_round(ds.select(decoder="mle"))
print("per-round rates:", pr.eps)
```

Next steps:

- [docs/config-reference.md](docs/config-reference.md): write your own config.
- [docs/cli.md](docs/cli.md#atomloss-gen): generate a campaign from a spec with `atomloss gen`
  and run it with `atomloss batch`.

## Reproducing the paper

For the **Belief-Matching** experiments, see [the guide](docs/belief-matching.md).
The following instructions cover the earlier decoder study. Its simulation figures
and tables use the campaigns below, with the exception of the
[correlated-loss figure](figures/README.md#paper-items).

1. **Spec.** `specs/<campaign>.toml` (`atomloss.spec/1`) declares the campaign: its axes
   (variant, Pauli/loss composition, decoder, ...), seeds, stopping and decoder settings. The
   exact p grids live in `specs/tables/`.
2. **Configs.** `atomloss gen` expands the spec into `configs/<campaign>/` and a `manifest.txt`.
   The generated configs are committed; `atomloss gen --check specs/*.toml` (also run by
   `tests/unit/test_gen_specs.py`) confirms that they are what the specs generate.
3. **Runs.** `atomloss batch` runs the configs and writes `results/<campaign>/`, mirroring
   `configs/`. One batch uses one machine; to spread a campaign over several machines, give each
   batch a different subdirectory. An interrupted batch resumes where it stopped.
4. **Figures.** `figures/*.py` read `results/` and write the figures and their numbers to
   `figures/out/`. [figures/README.md](figures/README.md) lists the script of every paper item.

```bash
uv run atomloss gen --check specs/*.toml                              # configs match their specs
uv run atomloss batch configs/near_threshold/envelope_mle --dry-run   # what a batch would run
uv run atomloss batch configs/near_threshold/envelope_mle             # run, resumable
uv run python figures/threshold_vs_composition.py                     # reads results/near_threshold
```

| Campaign | Configs | Decoders | Used for |
|---|---|---|---|
| `near_threshold` | 242 | one per config, on a p grid centred on its own threshold | thresholds against the loss contribution, collapse plots, teleportation and transversal-CNOT thresholds |
| `medium_error_rate` | 107 | Envelope-MLE + Average-MLE (`milp/`) or Marginal- + Envelope-Matching (`matching/`) | effective distance up to d = 9, decoder ratios, the configuration cube at d = 9 |
| `small_error_rate` | 103 | as medium_error_rate | effective distance further below threshold: teleportation, transversal CNOT, pure loss at d = 11 |
| `large_distance` | 22 | Marginal-Matching + Envelope-Matching | the matching decoders up to d = 13 |
| `distance_scaling` | 4 | Envelope-MLE + Average-MLE | error suppression with d at p = 1.5 % |
| `order_ablation` | 8 | Average-MLE | fixed against alternating CNOT orders |
| `configuration_cube` | 4 | Envelope-MLE + Average-MLE | the configuration cube and the decoder/schedule ablation at pure loss, p = 2 %, d = 9 and 11 |
| `reset_measurement` | 15 | Naive Matching | sensitivity to measurement against reset errors |
| `envelope_ablation` | 2 | Envelope-MLE with both envelopes | Pauli envelope against removing the gates of lost atoms |
| `solver_sensitivity` | 4 | Envelope-MLE with a 60 s and a 300 s time limit | how the solver time limit changes the corrections |
| `envelope_matching_tuning` | 66 | Envelope-Matching, untuned | the Envelope-Matching weight searches, run by `atomloss tune` (not by `batch`) |
| `envelope_bp` | 12 | Envelope-BP and its ablations, Envelope-Matching, Envelope-MLE (`mle/`) | exploratory comparison of Envelope-BP with Envelope-Matching on Mid-SWAP memory, d = 5, 7, 9, fixed budget of 50,000 patterns × 2 shots per point (`figures/envelope_bp.py`) |

**Envelope-Matching weights.** The Envelope-Matching configs (`near_threshold/envelope_matching`,
`large_distance`, `medium_error_rate/matching`, `small_error_rate/matching`) read their weights
from `specs/tables/envelope_matching_weights.toml`, which holds the weights of the tuning campaign.
To tune them again:

1. tune the `envelope_matching_tuning` configs with `atomloss tune --values-dir`;
2. collect the weights into the table with `atomloss tune --collect-only --table`;
3. regenerate the four campaigns with `atomloss gen --force`, which writes the weights into their
   Envelope-Matching configs;
4. run those configs with `atomloss batch`.

[specs/README.md](specs/README.md#envelope-matching-weights) has the exact commands. All other
configs, including the MILP campaigns, keep their original config hashes. The two studies
`envelope_bp/main` and `envelope_bp/z_graph` also read the table. If you retune, regenerate
them with `atomloss gen --force specs/envelope_bp.toml`. The `relay` and `mle` studies use
no tuned weights.

The earlier study’s result files are committed in `results/`. Its figure scripts read
those files directly. Run new campaigns with a separate `--results-root DIR` to keep
the archived results intact.

## Documentation

| Document | Content |
|---|---|
| [docs/belief-matching.md](docs/belief-matching.md) | Reproduce BMPE, Independent-Prior, three-weight Envelope-Matching and the MILP comparisons |
| [docs/config-reference.md](docs/config-reference.md) | Every section and field of the `atomloss/1` config format and of the `atomloss.spec/1` experiment specs |
| [docs/results-format.md](docs/results-format.md) | Result files (`atomloss.result/1`), the estimators and their formulas, ledger, per-shot files, seeds and reproducibility |
| [docs/cli.md](docs/cli.md) | Every `atomloss` command, with exact usage text and examples |
| [docs/architecture.md](docs/architecture.md) | Package map, data flow, the fast sampler and the decoders in brief |
| [specs/README.md](specs/README.md), [figures/README.md](figures/README.md), [notebooks/README.md](notebooks/README.md) | Campaign specs; paper figure scripts; tutorial notebooks |

## Repository map

```text
src/atomloss/
  config/       atomloss/1 schema (frozen dataclasses), strict loader, hashes, atomloss.spec/1 generator
  circuits/     surface-code loss circuits: variants as data, experiments, noise/loss emitter, viewers
  loss/         loss model tables, fast sampler, per-pattern regeneration, reference sampler
  decoders/     BP, matching and MILP decoders, Gurobi backend, DEM/row/pattern builders,
                prep cache, tuning
  sim/          seeds, loop plan and stopping rule, scheduler, fork pool, watchdog, batch planning
  results/      atomloss.result/1 schema, estimators, resume ledger, merge, provenance
  analysis/     tidy dataset, per-round rates, fits, thresholds, distance scaling, comparisons
  plotting/     paper names, colours and style; figure functions
  cli/          one module per atomloss command
configs/
  examples/     annotated example configs (quick, memory_midswap, transversal_cnot, teleportation)
  <campaign>/   configs generated from specs/, with a manifest.txt for atomloss batch
specs/          campaign specs (atomloss.spec/1) and tables/ (exact p grids, weight-tuning points,
                Envelope-Matching weights)
results/        result files mirroring configs/ (JSON committed; ledgers and sidecars not in git)
benchmarks/     paired counts, solver checks and sweep data for Belief-Matching
patches/        optional PyMatching patch and build instructions
figures/        figure scripts for the earlier campaigns
tools/          numerical analysis, regression fixtures and sampler benchmarks
tests/          unit/, golden/, statistical/, integration/ and fixtures/
docs/           user documentation
notebooks/      tutorials: 01_quickstart, 02_circuits_and_loss, 03_analysis
```

## Tests

```bash
uv run pytest                      # default subset: fast tests incl. golden fixtures (~10 s on 32 cores)
uv run pytest -m gurobi            # MILP decoder tests; skip without a Gurobi license
uv run pytest -m slow              # long-running tests
uv run pytest -m statistical       # statistical tests of the sampler
uv run pytest -m "gurobi or slow"
```

| Marker | Meaning | In the default run |
|---|---|---|
| `golden` | compares against the stored regression fixtures (`tests/fixtures/golden/`); after an intended change of behaviour, regenerate them with `tools/make_fixtures.py` and review the diff | yes |
| `gurobi` | needs gurobipy and a license; skipped if `gp.Env()` cannot start | no |
| `slow` | long-running | no |
| `statistical` | statistical tests of the sampler against exact distributions and the reference sampler | no |

The default selection is set in `pyproject.toml`: `-m 'not slow and not gurobi and not
statistical'`. Tests run in parallel with pytest-xdist (`-n auto`, at most 32 workers; the
default subset takes ~2 min on one core, the marked tests ~12 min). Add `-n0` to run serially, e.g.
for a single test or a debugger. pytest-timeout fails any test that runs longer than 15 minutes, so a
hung worker pool cannot block the run.

GitHub Actions (`.github/workflows/ci.yml`) runs ruff, basedpyright and the default subset on every
push and pull request, and the slow and statistical tests that do not need Gurobi on pushes to
`master` (or by hand). The pip build of gurobipy only carries a size-limited license, so the
`gurobi` tests are run locally. `tests/integration/test_docs.py` runs the examples of this README
and of `docs/`. A code block runs when the line before it is `<!-- runnable -->`; markers can be
added, as in `<!-- runnable: gurobi -->` (the long example sessions of `docs/cli.md` and
`docs/results-format.md` are marked `slow`). The same file also checks that the command usage text
in `docs/cli.md` and the field tables in `docs/config-reference.md` match the code.

## License

atomloss is released under the [MIT License](LICENSE).
Upstream PyMatching code in the [optional patch](patches/pymatching/)
retains its [Apache License 2.0](patches/pymatching/LICENSE).
