# Belief-Matching with Pauli Envelopes

This guide covers the memory and repeated transversal-CNOT experiments in
*Belief-Matching with Pauli Envelopes for Atom-Loss Decoding on Surface Codes*.
Use the [checked-in data](../benchmarks/belief_matching/) for statistical analysis
or the [campaign](../configs/belief_matching/) to generate new samples. Run the
commands below from the repository root with Python 3.13 and uv.

## Read the operating points

The following examples use the core dependencies. They require no solver license.

```bash
uv sync --locked
uv run python tools/belief_matching.py --circuit transversal --comparator ip --d 11 13 --block
uv run python tools/belief_matching.py --comparator milp --d 5
uv run python tools/belief_matching.py --comparator milp --pooled
uv run python tools/belief_matching.py --study higher --csv > higher.csv
```

Each line compares BMPE, one other decoder and Envelope-Matching (EM) on the
same shots. The default rates are per-round probabilities. `--block` switches to
**percent per 3d-round circuit**, the units in the appendix tables. `--csv` includes
failure counts, rates and bootstrap intervals for ratios in both directions.

For example, at CNOT distance 3, loss share 0.8 and physical rate 0.0072, the
100,000 shots give 4,370 BMPE, 4,707 Independent-Prior and 6,678 EM failures.
The corresponding block rates are 4.370%, 4.707% and 6.678%.

The MILP uses a **0.1% relative objective gap** (`MIPGap = 0.001`). This
tolerance applies to the error-pattern objective and gives no bound on the
logical error rate. At the six fixed distance-5 points, BMPE/MILP per-round
ratios range from 1.21 to 1.74. BMPE closes 73.44% to 94.32% of the
EM-to-MILP gap, computed as `(ε_EM − ε_BMPE) / (ε_EM − ε_MILP)`.

At the largest distances the fixed-point results depend on the noise mix.
For memory at d = 13, the BMPE/MILP ratios are 0.91, 2.31 and 1.91 for
η = 1, 0.8 and 0.5, respectively. The 95% interval at pure loss includes one.
For transversal CNOT at d = 11 the ratios range from 6.20 to 6.92,
with just 10–14 MILP failures per 100,000 shots. To inspect the individual
points and their intervals, run the following commands.

<!-- runnable -->
```bash
uv run python tools/belief_matching.py --comparator milp --circuit memory --d 13
uv run python tools/belief_matching.py --comparator milp --circuit transversal --d 11
```

## Run one point

The example below uses a small sample to check the installation and the
two-replica layout. It writes a new result and its per-shot sidecars to
`scratch/demo/`. The replay command emits one row in the
[paired data format](../benchmarks/belief_matching/README.md).

<!-- runnable -->
```bash
uv run atomloss gen --check specs/belief_matching.toml
uv run atomloss run configs/belief_matching/fixed/transversal/p0.2_l0.8.toml \
    --points d=3 --workers 2 --max-shots 128 --results-root scratch/demo
uv run python tools/replay_belief_matching.py \
    scratch/demo/belief_matching/fixed/transversal/p0.2_l0.8.json --d 3 --comparator ip
```

For the full 100,000-shot result, omit `--max-shots 128` and choose a fresh
results directory. A smaller final block can sample a different stream, so the
demo is only an installation check. To reproduce a comparison across two files,
use the same shot budget for both and keep their `.shots/` directories.

```bash
uv run atomloss run configs/belief_matching/fixed/transversal/p0.2_l0.8.toml \
    --points d=3 --workers 4 --results-root scratch/full
uv run python tools/replay_belief_matching.py \
    scratch/full/belief_matching/fixed/transversal/p0.2_l0.8.json --d 3 --comparator ip
```

The replay tool verifies the config, RNG layout, pattern order, observables,
decoder statuses and first two moments of the error counts. For decoders saved
together it also checks the number of shots on which just one decoder failed
and the cross moment of failures per loss pattern. With a separate `--other`
file it checks that both runs used the same circuit, point, sampling settings
and block sizes before reconstructing the paired histogram.

## Campaign layout

The [spec](../specs/belief_matching.toml) and
[exact physical rates](../specs/tables/belief_matching_grids.toml) generate 33
configs. Paths below are relative to `configs/belief_matching/`. Each study
contains one file per circuit and composition. All distance ranges use odd d.

| Study | Memory d | CNOT d | Protocol |
|---|---|---|---|
| `fixed` | 5–13 | 3–13 | BMPE, IP and EM, plus Z₁-only BP on CNOT. 100,000 shots per point. |
| `milp` | 5–13 | 3–11 | All-detector Envelope-MLE on the same 100,000 shots. |
| `unflagged` | 5–9 | — | Unflagged-loss factors (UF) on the fixed stream. |
| `higher` | 5–9 | — | BMPE, EM and MILP at higher p. 100,000 shots per point. |
| `higher_large` | 11, 13 | — | Higher-p check with 24,576 shots per point. |
| `tail` | 5–9 | 3–7 | Low-p sweep. At least 500 errors and one loop. |
| `near` | 5–11 | 3–9 | Near-threshold sweep. At least 1,500 errors and five loops. |

| File stem | Loss share η | Memory p | CNOT p | Higher memory p |
|---|---:|---:|---:|---:|
| `p0.0_l1.0` | 1 | 0.0200 | 0.0120 | 0.0260 |
| `p0.2_l0.8` | 0.8 | 0.0131 | 0.0072 | 0.0155 |
| `p0.5_l0.5` | 0.5 | 0.0080 | 0.0050 | 0.0095 |

The first number in the stem is the Pauli share. Pure loss uses a Pauli
multiplier of 1e-8 to keep the MILP feasible. The loss, idle-loss and herald-flip
multipliers are η/2. The Mid-SWAP schedule alternates the N0/N3 and Z0/Z3 orders.
Each run uses seed 1001 and two Pauli replicas per loss configuration, with up to
4,096 configurations per block. The two sweeps stop each decoder independently
at the end of a loop, with a cap of one million shots. Their first loop has
2,000 shots. Subsequent budgets grow by a factor of 1.5 up to 50,000.

To plan a batch before committing compute time, use the CLI's dry-run mode.

```bash
uv run atomloss batch configs/belief_matching/fixed --dry-run --results-root scratch/full
```

### Decoder labels

| Label | Meaning |
|---|---|
| `ebp_rt_av1` | BMPE. All detectors, one exclusivity factor per flag, up to five layered sum-product sweeps and posterior averaging starting with sweep 1. |
| `ebp_or_rt_av1` (`ip`) | Independent-Prior Belief-Matching. Same schedule and detectors as BMPE with `exactly_one = false`. |
| `ebp_z1_rt_av1` (`z1`) | BMPE restricted to the CNOT target’s Z₁ detectors. |
| `ebp_rt_av1_uf` (`uf`) | BMPE with additional factors for unflagged losses. |
| `em_pub` | Three-weight Envelope-Matching, with the rule below. |
| `envelope_mle` (`milp`) | All-detector Envelope-MLE with a 0.1% relative MIP gap. |

Matching reads the Z₀ observable on memory or Z₁ on CNOT. In `em_pub`, the loss
contribution to the flagged atom's own measurement flip has weight zero. Other
time-like contributions get 0.25 times the mean base edge weight. Space-like and
boundary contributions get 0.5 times that mean. Parallel contributions merge by
independent XOR. The scale is one for every distance. The earlier
[`envelope_bp` campaign](../specs/README.md#envelope-bp) uses seed 48 and its
own decoder variants and weight searches.

## Reproduce a MILP comparison

These steps require the `gurobi` extra and access to an appropriate Gurobi
license. Keep credentials outside the checkout. Use the 100,000-shot fixed
result from the preceding example. Large distances can take substantial CPU
time. The first command runs the solver, and the second retries any timeouts
before reporting the paired result.

```bash
uv run --extra gurobi atomloss run configs/belief_matching/milp/transversal/p0.2_l0.8.toml \
    --points d=3 --workers 4 --results-root scratch/full
uv run --extra gurobi python tools/replay_belief_matching.py \
    scratch/full/belief_matching/fixed/transversal/p0.2_l0.8.json \
    --other scratch/full/belief_matching/milp/transversal/p0.2_l0.8.json \
    --d 3 --comparator milp --retry --workers 4
```

Each nontrivial shot starts a fresh model with one thread and a 60 s limit.
The native result retains any first-pass timeouts. With `--retry`, the replay
tool regenerates only the blocks with timeouts. It retries the affected shots
from scratch at the same 0.1% gap, allowing 300 s, then 1,200 s and finally
10,800 s if needed. Before accepting a retry it checks solver status and bound,
parity equations, one-hot constraints, observable and objective. It refuses to
report unresolved results and leaves the original files unchanged.

The number of timeouts can depend on the hardware, solver version and load.
Compare against the [solver diagnostics](../benchmarks/belief_matching/solver.csv).
Use a fresh results directory when moving from 1% to 0.1%. To replay old 1%
files, use the matching [configurations and tools at `dcf3fc6`](https://github.com/liupengy19/atomloss/tree/dcf3fc6).

For the `higher` studies, pass the combined result with `--comparator milp --retry`.
For UF, pass the memory `fixed` result with `--other` pointing to the corresponding
`unflagged` result and `--comparator uf`. IP and Z₁ use the `fixed` file alone.

## Recompute the finite-size crossings

Run the following command to reconstruct the 354 sweep points, 30 crossings
and 12 crossing ratios from the [loop histograms](../benchmarks/belief_matching/sweep_loops.csv).

<!-- runnable: slow -->
```bash
uv run python tools/sweep_belief_matching.py --out scratch/sweeps
```

To regenerate the loop counts from simulations, complete both sweeps under
one results root. These commands run all 354 points. The analysis checks
the configuration, sampling layout, stopping rules, error totals, sums of
squared errors per loss pattern and the paired statistics on shared shots
before fitting the crossings.

```bash
uv run atomloss batch configs/belief_matching/tail --workers 4 --results-root scratch/sim
uv run atomloss batch configs/belief_matching/near --workers 4 --results-root scratch/sim
uv run python tools/sweep_belief_matching.py --results-root scratch/sim --out scratch/recovered
```

The fit uses physical rates shared by adjacent distances, with observed block
LER at most 0.45 on each curve. The fit window spans 0.7 to 1.45 times the
geometric centre of the first crossing bracket. If there is no bracket, the
centre is the relevant endpoint. The full eligible grid is used if fewer than
three points remain. Report a bound when the fitted crossing lies outside the
window, retaining the censoring in the bootstrap interval. CNOT distance 3
appears in the rate curves. Crossing ratios use the two largest distance pairs
for each circuit.

## Check decoder timing

The [timing tool](../tools/time_belief_matching.py) measures the one-shot decoder
on development seed 21 and checks the predictions against the batch interface.
It uses 100 warm-up and 1,000 timed shots per pass by default. The reported value
is the median of three run means. The per-round number is an amortized throughput
measure for the full 3d-round circuit.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
uv run python tools/time_belief_matching.py configs/belief_matching/fixed/memory/p0.0_l1.0.toml --d 5
```

Use one pinned core on an otherwise idle chiplet. The tool labels each result
`rebuild`, `in-place`, or `mixed` if a session used both paths.
The [optional PyMatching build](../patches/pymatching/) adds in-place weight
and observable updates. With that build, `--decoder compare` times both BMPE
paths on the same shots and checks every prediction. The locked environment
uses the upstream wheel and rebuilds the graph. The archived BMPE timings used
an earlier local build. See the [benchmark notes](../benchmarks/belief_matching/)
for measurement conditions.

The [d = 5 MILP measurements](../benchmarks/belief_matching/milp_timings.csv)
use a separate protocol with 20 warm-up and 200 timed shots per pass.
Across the six points the 0.1% MILP took 4.99–9.35 ms per round on memory
and 17.07–27.08 ms per round on CNOT. The MILP/BMPE time ratio compares
these runs with the original in-place BMPE timings.
