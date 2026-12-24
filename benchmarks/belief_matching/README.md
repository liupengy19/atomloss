# Belief-Matching benchmark data

The [reproduction guide](../../docs/belief-matching.md) gives the commands, decoder
labels and experimental settings. These CSVs contain aggregate results. Native
`atomloss.result/1` files and their resumable ledgers use a different format.

## Fixed operating points

[paired.csv](paired.csv) has one row for each **comparison**. BMPE and EM counts
repeat when several controls share the same sample. Count shots once per
`(study, circuit, d, eta, p)` when computing the total sample size. The 33 fixed
points include 30 MILP comparisons with 100,000 shots each. The 15 higher-p
memory points use a separate stream. The file records p and η as fractions.

For example, run this command from the repository root to read the six
large-distance Independent-Prior entries as whole-circuit percentages.

<!-- runnable -->
```bash
uv run python tools/belief_matching.py --circuit transversal --comparator ip --d 11 13 --block
```

The columns `h000` through `h222` give a joint histogram. The three indices
count failures by BMPE, the selected comparator and EM, in that order, among
two Pauli replicas of one loss configuration. For example, `h102` counts
configurations where BMPE failed once, the comparator succeeded twice and EM
failed twice. Summing the 27 bins gives half the number of shots. The histogram
retains the information needed for the paired cluster bootstrap. Single-shot
discordances for BMPE and the MILP are in [solver.csv](solver.csv).

The block logical error rate is `q = errors / shots`. Convert it to the
equivalent per-round probability as `ε = (1 − (1 − 2q)^(1/(3d))) / 2`.
[The analysis tool](../../tools/belief_matching.py) draws 4,000 multinomial
resamples of the loss configurations. It takes ratios after converting each
draw to the requested units. Intervals use the 2.5th and 97.5th percentiles.
Pooling holds the sample size in each of the three η strata fixed.

The PCG64 seed sequence starts with `[20261106, family, d, 10η]`. Family is 0
for memory, 1 for higher-p memory and 2 for CNOT. Append 1 for IP on memory or
Z₁-only BP on CNOT. Append 2 for UF on memory or IP on CNOT. MILP uses the
four elements alone.

## All-detector MILP

The MILP rows in [paired.csv](paired.csv) use a **0.1% relative objective gap**
(`MIPGap = 0.001`). The 30 fixed settings contribute 3,000,000 shots. The
15 higher-p memory settings contribute 1,047,456 more. We reused the original
loss configurations and Pauli draws and kept the BMPE and EM predictions
fixed. Each nontrivial shot started a fresh model in Gurobi 13.0.3 with
one thread, without a starting solution from the earlier run.

[solver.csv](solver.csv) records the original 60-second limit hits, changed
predictions on retry, completed solves, trivial shots, residual limits, fallbacks,
maximum absolute discrepancy on objective replay and maximum relative solver gap.
`bmpe_only` and `milp_only` count failures unique to the named decoder.
`both` counts failures of both decoders on the same shot. We retried each
timeout from scratch at the same gap. Of 10,614 timeouts, 10,536 were resolved
with a 300 s limit, 77 with 1,200 s and one with 10,800 s. All 4,046,479
nontrivial shots passed the parity, one-hot, observable, objective and 0.1%
bound checks. The remaining 977 shots were trivial. No fallback predictions
enter the reported counts.

### Paired comparison with the 1% run

[milp_gap.csv](milp_gap.csv) compares each point with the
[previous 1% data](https://github.com/liupengy19/atomloss/tree/dcf3fc6/benchmarks/belief_matching)
on identical shots. Tightening the tolerance changed 7,199 final predictions,
correcting 4,736 errors (`fixed`) and introducing 2,463 (`introduced`).
The `changed_predictions` column of `solver.csv` has a different reference.
It counts changes between primary and retried predictions within the 0.1% run.

`change_pp` is the 0.1% block error rate minus the 1% rate in percentage points.
For each loss configuration, the difference in failure counts across its two
replicas ranges from −2 to +2. The five `delta_*` columns count configurations
in that order. The 95% intervals use 4,000 multinomial draws from those bins.
For this comparison the PCG64 seed is `[20261223, family, d, 10η]` with family
0 for fixed memory, 1 for CNOT and 2 for higher-p memory.

## Sweeps and timing

- [sweep.csv](sweep.csv) contains 354 points. Each decoder stops independently.
  `ler` means block probability and `eps` means per-round probability. The two
  ratios divide BMPE by EM. An empty ε indicates a block rate of at least 0.5.
  The fit and ratio calculations exclude block rates above 0.45. Intervals use
  2,000 paired bootstrap draws within each loop, preserving the shared prefix.
- [sweep_loops.csv](sweep_loops.csv) records all 1,859 sampling loops. Each
  `hij` counts loss patterns with i BMPE and j EM failures. An inactive decoder
  is assigned zero failures and contributes no shots. The PCG64 bootstrap seed
  sequence is `[20261106, 3, index]`, where `index` identifies the point.
- [crossings.csv](crossings.csv) gives finite-size crossings. For each distance
  pair, the fit uses a quadratic in log p for log ε and a binomial likelihood
  for block errors. `p_fit` lists the included physical rates. `pc` denotes an
  interior crossing. `kind` and `bound` describe estimates outside the fitted range.
  [crossing_ratios.csv](crossing_ratios.csv) reports BMPE / EM. A blank endpoint
  denotes an open bound.
- [timings.csv](timings.csv) covers 24 development points on an AMD EPYC 7763.
  Times are medians of run means in milliseconds. Each run used 100 warm-ups
  and 1,000 measured shots, with one pinned core per chiplet. Divide the
  per-shot time by 3d for the per-round time. EM used stock PyMatching 2.4.0
  with a graph rebuild per shot. The separate BMPE timing measurements used
  a local PyMatching build with `Matching.set_edge_weights`. The original patch
  was unavailable. The [release patch](../../patches/pymatching/) implements
  the same interface independently. The stock build reproduces the accuracy
  experiments. Timings can differ between builds.
- [milp_timings.csv](milp_timings.csv) covers the six fixed d = 5 points.
  `milp_1` and `milp_2` are pass means in ms/shot at 0.1%. The two `control_*`
  passes remeasured 1% on the same machine, swapping sockets between passes.
  Each worker ran on one core with its chiplet otherwise idle. We sampled
  550 loss configurations with two Pauli replicas each on seed 21, warmed up on
  shots 1000–1019, then timed individual `session.decode` calls on shots 0–199.
  Every nontrivial call built a fresh model. We took the median of the two
  pass means and divided by 15 for ms/round. `milp_over_bmpe` uses the original
  BMPE time in `timings.csv`. `milp_over_control` uses the fresh 1% measurement.
- [backend_timings.csv](backend_timings.csv) measures the release patch separately
  at the same 24 points. Both BMPE paths use the same wheel. The first path
  rebuilds the graph and the second updates it in place. Each pair of passes
  uses the same seed-21 input. The order alternates, starting with a rebuild.
  `rebuild_1` to `rebuild_3` and `inplace_1` to `inplace_3` are the six run
  means in ms/shot. Each includes BP and matching. `speedup` divides the median
  rebuild time by the median in-place time. The [comparison command](../../patches/pymatching/)
  verifies identical predictions and checks graph reuse.

Across the 12 points for each circuit, the median speedup was 1.41× for
memory and 1.29× for CNOT. The largest in-place time per round was 0.409 ms
on memory (d = 11) and 0.753 ms on CNOT (d = 9), both at η = 1. These values
are the largest of the point medians after dividing by 3d. They measure
whole-block throughput. They do not bound latency for individual shots.

The BP and EM reference computations used atomloss `9a2a374`. The MILP rerun
used the simulator at `dceb823`. Both commits are ancestors of this branch.
The seed for the accuracy results was 1001. The timing sample used seed 21.
