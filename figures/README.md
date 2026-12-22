# Paper figures

For the BMPE paper, see the [Belief-Matching reproduction guide](../docs/belief-matching.md).
This directory covers the earlier simulation campaigns. Each script reads result files
through `atomloss.analysis` and `atomloss.plotting` and writes its figures together with a CSV of
the plotted numbers (the table view of the figure) to `--out` (default `figures/out/`, ignored by
git).

## Running

```bash
uv run --offline python figures/threshold_vs_composition.py          # all defaults
uv run --offline python figures/collapse.py envelope_mle mid_swap p0.0_l1.0
uv run --offline python figures/combined_decoders.py --pair envelope_mle,average_mle --format png
uv run --offline python figures/reset_measurement.py --distance 5 --p 0.008
for s in figures/[a-z]*.py; do uv run --offline python "$s"; done    # everything, ~30 s
```

**Results root.** The scripts read the campaign directories below `--results-root` (default
`results/`, where `atomloss batch configs/<campaign>` writes the runs of the `specs/` campaigns,
mirroring `configs/`). Any other directory with the same campaign directories works
(`--results-root DIR`), e.g. results copied from another machine. A script reads whole campaign
directories (`<root>/near_threshold`, ...) and selects records by column (decoder type and label,
variant, experiment, composition, distance), so the layout below a campaign does not matter: one
config per decoder family (`<family>/<variant>/<composition>.json`), one file per decoder label,
or separate `_d9` / `_d11` runs, which join the series of their configuration. A figure whose
data is missing is skipped with a note on stderr.

**Common options.** `--out DIR`, `--format pdf|png|svg`, `--plain` (matplotlib defaults instead of
the paper style). Scripts with threshold fits also take `--bootstrap N` (200), `--seed` and
`--jobs N` (min(16, CPUs); results do not depend on it). Script options: `collapse.py [DECODER
CODE COMPOSITION]...`, `combined_decoders.py --pair PAIR`, `reset_measurement.py --distance D --p
P` (default d = 7, p = 0.008), `best_hyperparams.py --weights FILE --search NAME --distance D`
(default `specs/tables/envelope_matching_weights.toml`, `large_distance`, 13),
`solver_sensitivity.py --a LABEL --b LABEL`, `order_ablation.py --code CODE --p-index I` (default
`meteor`, 2), `timeouts.py --distance D` (default 9). The same figures, one at a time, also come
from `atomloss plot KIND --results GLOB ...`.

## Paper items

| Paper item (by caption or topic) | Script | Outputs |
|---|---|---|
| Envelope-MLE vs Average-MLE on Mid-SWAP and Swap: a) threshold vs loss contribution, b) effective distance vs d at η = 1 up to d = 11, c) effective distance at d = 9 vs η, d) distance scaling at η = 90 %, p = 1.5 % | `combined_decoders.py --pair envelope_mle,average_mle` | `envelope_mle_vs_average_mle_combined`, `envelope_mle_vs_average_mle_ratios` (rate ratios of the pair, 95 % intervals), CSVs |
| Envelope-Matching vs Marginal-Matching: a) threshold, b) effective distance vs d at η = 1, c) effective distance at d = 13 vs η | `combined_decoders.py --pair envelope_matching,marginal_matching` | `envelope_matching_vs_marginal_matching_combined`, `..._ratios`, CSVs |
| The panels a) of both comparisons as figures of their own; the thresholds quoted in the evaluation (3.35 % → 4.75 %, 4.18 %, 3.89 %, the 42 % increase, which is the introduction's "over 40 % higher thresholds"; 3.42 % → 4.38 %, the 30 % increase) | `threshold_vs_composition.py` | `envelope_mle_vs_average_mle_threshold`, `envelope_matching_vs_marginal_matching_threshold`, `threshold_vs_composition.csv`, `thresholds.toml` (`atomloss.thresholds/1`, for `gen` specs) |
| The panels b), c) of both comparisons as figures of their own; the effective distances quoted in the evaluation (6.9, 8.8, 11.3 at d = 7, 9, 11); the introduction's "30 % higher effective distances" (Envelope-MLE / Mid-SWAP against Average-MLE / Swap at η = 1, d = 9 and 11) | `effective_distance.py` | `<pair>_distance` (a panel per d), `<pair>_distance_avg`, `<pair>_distance_all_loss`, `effective_distance.csv`, `relative_distance.csv` |
| Panel d) of the MLE comparison; the 6x error suppression at p = 1.5 %, η = 90 % | `distance_scaling.py` | `distance_scaling_<composition>`, `distance_scaling.csv`, `distance_scaling_ratio.csv` |
| Envelope-Matching vs Marginal-Matching on transversal logical circuits with Mid-SWAP (threshold; effective distance at d = 7) | `transversal.py` | `transversal_combined`, `transversal_threshold`, `transversal_distance`, `transversal_distance_all_loss`, `transversal.csv` |
| Introduction: the four decoder-circuit combinations at pure loss and p = 2 % (d = 9, 11), and the factors 3.0–8.4, 13.7x at d = 9, 26.3x at d = 11 | `decoder_schedule_ablation.py` | `decoder_schedule_ablation_pure_loss`, `decoder_schedule_ablation.csv` |
| Teleportation circuit vs Mid-SWAP (threshold; effective distance at d = 7); its threshold 0.5 % to 1 % lower | `teleportation.py` | `teleportation_combined`, `teleportation_threshold`, `teleportation_distance`, `teleportation.csv` |
| Measurement and reset error sensitivity of Mid-SWAP, Swap and the standard circuit | `reset_measurement.py` | `reset_measurement`, `reset_measurement.csv` |
| Optimal Envelope-Matching hyperparameters at d = 13 vs loss contribution (needs the tuned weights table) | `best_hyperparams.py` | `best_hyperparams`, `best_hyperparams.csv` |
| Impact of the Pauli envelope (vs removing the gates of lost atoms) on Swap and Mid-SWAP at d = 5, 7 | `envelope_ablation.py` | `envelope_ablation`, `envelope_ablation.csv`, `envelope_ablation_fits.csv`, `envelope_ablation_ratio.csv` |
| Attribution appendix: the configuration cube of eight configurations at pure loss, p = 2 % (d = 9, 11); the order/boundary factors 1.2–2.3 (d = 9) and 1.2–3.5 (d = 11) | `configuration_cube.py` | `configuration_cube`, `configuration_cube_d9_pure_loss`, `configuration_cube_d11_pure_loss`, `configuration_cube.csv` |
| Attribution appendix: the table of thresholds (η = 1, 0.5) and effective distances (d = 9, 11) of the four decoder-circuit combinations | `ablation_table.py` | `ablation_table.csv`, `ablation_table.tex` |
| Attribution appendix: the stabilizer-order control (fixed vs alternating order, Average-MLE): 1.02, 1.30, 1.37, 1.50 at pure loss; 1.0 → 1.30 at η = 0.5 | `order_ablation.py` | `order_ablation`, `order_ablation.csv` |
| Solver timeouts: the time-limited share of the MILP decodes at d = 9 (< 0.02 %, 1.2 % near threshold for Envelope-MLE on Mid-SWAP) | `timeouts.py` | `timeouts.csv` |
| Solver timeouts: the re-decoding under two Gurobi settings (time-limit hits, logical failures, changed corrections) | `solver_sensitivity.py` | `solver_sensitivity.csv`, `solver_sensitivity.tex` |
| Threshold crossing of Envelope-MLE on Mid-SWAP at η = 1, d = 5, 7, 9 | `collapse.py` (= `atomloss plot collapse`) | `collapse_envelope_mle_mid_swap_p0.0_l1.0`, `collapse.csv` |
| Not a paper figure: effective distance of the order/boundary settings of the cube across d and η | `configuration_panels.py` | `configuration_panels_all_loss`, `configuration_panels_relative_distance`, `configuration_panels.csv` |
| Exploratory comparison of Envelope-BP against Envelope-Matching on Mid-SWAP memory at d = 5, 7, 9 (campaign `envelope_bp`): LER and paired ratios, the ablations, the relay / Z-graph / Envelope-MLE studies, decoding times | `envelope_bp.py` | `envelope_bp_ler`, `envelope_bp_ratio`, `envelope_bp_ratios.csv`, `envelope_bp_ablation.md`, `envelope_bp_studies.md`, `envelope_bp_runtime.md` |

`best_hyperparams.py` is skipped while the weights table is empty: the table is filled by
`atomloss tune --table` (see `specs/README.md`). The other scripts need the runs of the campaigns
they name in their docstrings.

**Not produced by these scripts.** The figure on experimental data (error suppression factor of
the decoders on published hardware data) uses external measurement data that is not part of this
repository. The correlated-loss figure (threshold and effective distance against the
correlated-loss contribution, and the 5.15 % → 7.82 % quoted with it) has no campaign in `specs/`
and no script here. Circuit diagrams and other schematic figures are not simulation results.

## Conventions

- **Names and styling** (`atomloss.plotting.names`): paper names (Envelope-MLE, Average-MLE,
  Envelope-Matching, Marginal-Matching, Naive Matching; Swap, Mid-SWAP, Meteor, Meteor-Swap,
  Toric Mid-SWAP, Rotated). Colour = decoder, the same in every figure (blue, red, green, plum,
  grey, and teal for Envelope-BP, checked for colour-vision
  deficiencies, with a solid line for the MILP decoders and a dashed one for the matching
  decoders as a second channel), marker = code; figures of a single
  decoder colour the codes instead (Mid-SWAP blue, Swap red, Rotated green) and the envelope
  ablation colours the envelopes. Curves per code distance use the decoder's hue, darker for
  larger d. The x axis of composition sweeps is the loss contribution η (the loss share Y of
  `pX_lY`). Thresholds are shown in percent.
- **Rates**: per-round rates use each point's real round count (3d for memory and the transversal
  CNOT, d for teleportation and the reset/measurement and envelope-ablation runs) and fold
  P > 1/2.
- **Error bars are 95 % intervals**: Wilson intervals of the rates (mapped to per-round rates),
  ±1.96 σ for slopes, bootstrap percentile intervals for thresholds, ratio intervals with the
  paired covariance when two decoders decoded the same shots. The LaTeX tables give standard
  errors in the last digits.
- **Fits**: effective distance and distance scaling are weighted least squares of ln ε (points
  with ≥ 10 errors); the threshold is the collapse fit of `atomloss.analysis.threshold` (profile
  scan + bounded least squares + bootstrap). Fits with p_c or ν on a bound of the fit window are
  drawn with an empty face and a ring (visible also on Mid-SWAP's `×`) and flagged in the CSV
  (`at_bound`). In collapse plots the y range follows the points: the interval of a point near
  P = 1/2 (up to ε = 50 %) runs off the axes; the scaling variable is shown in percent like p.
- **Ratios carry intervals**: cube and square edges, the distance-scaling improvement arrow, the
  decoder-ratio figures and the order ablation show the ratio and its 95 % interval.
