# Experiment specs

One declarative spec (`atomloss.spec/1`) per campaign. `atomloss gen` expands a spec into the
`atomloss/1` configs of `configs/<campaign>/` and a `manifest.txt` for `atomloss batch`. The format
is documented in `docs/config-reference.md` (experiment specs) and in `src/atomloss/config/spec.py`
(module docstring).

```bash
uv run --offline atomloss gen specs/*.toml            # write missing configs, report the rest
uv run --offline atomloss gen specs/*.toml --check    # exit 1 unless configs/ is up to date
uv run --offline atomloss gen specs/near_threshold.toml --list
uv run --offline atomloss batch configs/medium_error_rate/milp   # matching/ waits for the weights
```

Paths in a spec (`out`, `manifest`) are relative to `--out-dir` (default: the current directory,
run from the repository root); table paths are relative to the spec file. Manifest lines are
relative to the manifest's directory. Existing configs are compared semantically: equal files
are left alone, differing ones (e.g. weights written by `atomloss tune --write-config`) are only
overwritten with `--force`. `tests/unit/test_gen_specs.py` fails when a committed tree is not what
its spec generates.

## Campaigns

For the BMPE paper, use [belief_matching.toml](belief_matching.toml).
The [reproduction guide](../docs/belief-matching.md) lists each study’s distances,
sample sizes and controls. The [figure scripts](../figures/README.md) cover the
earlier campaigns.

| Spec | Configs | Decoders per config | Output layout |
|---|---|---|---|
| `belief_matching` | 33 | combined per study (1–4) | `{study}/{circuit}/{composition}` |
| `medium_error_rate` | 107 | combined per family (1–2) | `{family}/{variant}/{composition}[_d9]` |
| `near_threshold` | 242 | one | `{decoder}/{variant}/{composition}[_d9]` |
| `small_error_rate` | 103 | combined per family (1–2) | `{family}/{variant}/{composition}[_d9,_d11]` |
| `large_distance` | 22 | combined (2) | `{variant}/{composition}` |
| `distance_scaling` | 4 | combined (2) | `{variant}/{composition}` |
| `order_ablation` | 8 | one (Average-MLE) | `{variant}/{orders}/{composition}` |
| `configuration_cube` | 4 | combined (2) | `{variant}/{composition}` |
| `reset_measurement` | 15 | one (Naive Matching) | `{variant}/{measure}` |
| `envelope_ablation` | 2 | combined (2 envelopes) | `{variant}` |
| `solver_sensitivity` | 4 | combined (2 time limits) | `{composition}` |
| `envelope_matching_tuning` | 66 | one (Envelope-Matching, untuned) | `{search}/{variant}/{composition}` |
| `envelope_bp` | 12 | combined per study (2–12) | `{study}/{composition}` |

`envelope_matching_tuning` holds the weight searches, which `atomloss tune` runs instead of
`atomloss batch` (see [Envelope-Matching weights](#envelope-matching-weights)). The exploratory
[`envelope_bp`](#envelope-bp) campaign uses its own seed, inference schedule and EM weights.
Four earlier campaigns isolate individual choices.

- `configuration_cube`: Envelope-MLE and Average-MLE at pure loss, p = 0.02, d = 9 and 11, on the
  four memory schedules (Swap, Mid-SWAP, Meteor, Meteor-Swap).
- `reset_measurement`: Naive Matching on Pauli-only Swap, Mid-SWAP and Rotated memory (fixed
  orders N0 / Z0, d rounds), measurement multiplier x and reset multiplier 2 − x
  (`m0.0` .. `m2.0`).
- `envelope_ablation`: Envelope-MLE with the Pauli envelope (`envelope_mle_pauli`) and with the
  gates of lost atoms removed (`envelope_mle_remove_gates`), loss-dominated Swap and Mid-SWAP
  memory with d rounds.
- `solver_sensitivity`: Envelope-MLE with a 60 s and a 300 s time limit (`envelope_mle_60s`,
  `envelope_mle_300s`, MIP gap 0) on the same shots, d = 9 Mid-SWAP, the near_threshold
  Envelope-MLE grids of p0.0_l1.0 .. p0.3_l0.7.

Names: decoders use the paper types (`envelope_mle` = Envelope-MLE, `average_mle` = Average-MLE,
`marginal_matching` = Marginal-Matching, `envelope_matching` = Envelope-Matching), and the variant
directories use short names (`swap` = Swap, `mid_swap` = Mid-SWAP, `meteor` = Meteor,
`meteor_swap` = Meteor-Swap, `toric_midswap` = Toric Mid-SWAP, `transversal` = Mid-SWAP
transversal CNOT, `teleportation[_no_idling]` = Rotated teleportation). Every config is tagged with
its axis entries (`meta.tags.variant`, `.composition`, `.pauli_share`, `.loss_share`, ...).

The conventions of the campaigns, and how the specs express them:

- **Composition `pX_lY`** (`pauli_loss_mix` axis): Pauli multipliers (reset, 1q/2q gates,
  measurement, idling) = X, with the regulariser 1e-8 when X = 0 (Envelope-MLE and Average-MLE
  need some Pauli noise); loss, idle-loss and herald multipliers = Y/2. `teleportation_no_idling`
  additionally sets both idle multipliers to 0 (an override).
- **Grids.** The p grids are 5-point grids with step 0.0008 / (X + Y/2) (0.0005 in
  large_distance; distance_scaling uses one p), centred on threshold estimates (scaled down
  outside near_threshold). The tables `tables/<campaign>_grids.toml` list each campaign's p grid
  explicitly, as exact floats (p enters every block seed bit for bit), and the specs read the
  grids from them.
- **`_d9` / `_d11` siblings** are a `dset` axis; the Meteor variants and the near-pure-loss mixes
  (`p0.001_l0.999`, `p0.01_l0.99`) of medium_error_rate sweep d = 3..9 in one config.
- **Seeds** are 48, except for the points whose overrides set seed 49 or 50.
- **MILP solver.** Envelope-MLE and Average-MLE run with `mip_gap = 0`: Gurobi must prove the
  solution optimal within the time limit (60 s; 300 s for `envelope_mle_300s`). A shot that hits
  the limit keeps the unproven incumbent, or falls back to Naive Matching without one, and counts
  as a solver timeout. A relative gap would let Gurobi stop at a near-optimal solution of another
  logical class, which raises the LER at large distances, where the objective values are large.
- **Envelope-Matching weights** come from the weights table (see below).

### Combining decoders

Where a campaign runs several decoders on the same physics, sweep, seed and stopping, the spec
combines them into one multi-decoder config (`combine_axes_into_decoders = ["decoder"]`): the
decoders decode the same shots (exactly paired comparisons, one sampling pass), each still stops on
its own `min_errors`, and the run produces one result file per physics. This applies to
medium_error_rate, small_error_rate, large_distance, distance_scaling and configuration_cube;
envelope_ablation and solver_sensitivity combine their `envelope` and `solver` axes the same way.
medium_error_rate and small_error_rate keep the MILP decoders (Envelope-MLE, Average-MLE) and the
matching decoders (Marginal-Matching, Envelope-Matching) in separate configs (`family` axis, `milp/`
and `matching/`): filling in the Envelope-Matching weights changes the `config_hash` of the matching
configs only, so the MILP results stay current. near_threshold keeps one decoder per config because
each decoder's p grid is centred on its own threshold (and some seeds differ), so the configs do not
share physics points.

### Envelope-BP

`envelope_bp` compares Envelope-BP (`type = "envelope_bp"`, seed 48)
with Envelope-Matching on Mid-SWAP memory with alternating orders: compositions `p0.0_l1.0`,
`p0.2_l0.8` and `p0.5_l0.5` at p = 0.02, 0.0131 and 0.008 (one p each), 3d rounds, and a fixed
budget per point of 50,000 loss patterns × 2 shots (`shots_per_pattern = 2`, `min_errors = 0`,
one loop of 100,000 shots). The `study` axis splits it into four directories, each with the
decoders it compares paired in one file; seed and physics are the same everywhere, so the studies
decode the same shots at their common distances:

| Study | d | Decoders |
|---|---|---|
| `main` | 5, 7, 9 | `envelope_matching` (tuned, `large_distance` search), `envelope_matching_default` ((0.1, 0.5) at every d), `envelope_bp` (defaults), `envelope_bp_or` (`exactly_one = false`), `envelope_bp_it3` / `_it5` / `_it15` / `_it30`, `envelope_bp_unflagged_prior`, `envelope_bp_unflagged_factors`, `envelope_bp_damping` (0.3), `envelope_bp_llr` |
| `relay` | 5, 7 | `envelope_bp`, `envelope_bp_it30`, `envelope_bp_relay` (16 legs × 30 iterations, γ ~ U[0, 0.5]) |
| `z_graph` | 5, 7 | `envelope_matching` (tuned), `envelope_bp_z` (`z_belief_matching`), `envelope_bp_icm`, `envelope_bp_prior_icm`, `envelope_bp_prior_marginal`, `envelope_bp_oracle` |
| `mle` | 5 | `envelope_mle` (all detectors), `envelope_bp` |

`main/` and `z_graph/` hold a tuned Envelope-Matching decoder, so they are run after the weight
tuning below (and regenerated with `atomloss gen --force specs/envelope_bp.toml`); `relay/` and
`mle/` (Gurobi) can run right away. `figures/envelope_bp.py` plots and tabulates the results.

## Envelope-Matching weights

The Envelope-Matching decoders of near_threshold, large_distance, medium_error_rate,
small_error_rate and envelope_bp (`main/`, `z_graph/`) read their weights `(w_time, w_space)` per
distance from `tables/envelope_matching_weights.toml` (schema `atomloss.weights/1`), with an
optional per-distance lookup keyed by `[search, variant, composition, "d<d>"]`: near_threshold
reads the `near_threshold` search (d = 5, 7, 9), large_distance the `large_distance` search of
Swap and Mid-SWAP (d = 3..13), medium_error_rate and small_error_rate the `large_distance` search
of Swap, Mid-SWAP and the transversal CNOT (d = 3, 5, 7), and envelope_bp the `large_distance`
search of Mid-SWAP (d = 5, 7, 9). A distance missing from the table is left
out of `weights`, so the decoder uses its default weights (0.1, 0.5) there and `atomloss batch
--dry-run` notes the missing weights. Configs without loss get no weights, before and after
tuning (the weights change nothing there, and `atomloss tune` gives none).

The table contains the results of the tuning campaign. The generated Envelope-Matching
configs in `near_threshold/envelope_matching`, `large_distance`, `medium_error_rate/matching`,
`small_error_rate/matching`, `envelope_bp/main` and `envelope_bp/z_graph` include these
weights. Changing the table affects only configs that use it. Other campaigns, including the
MILP configs and the `envelope_bp/relay` and `envelope_bp/mle` studies, keep their config hashes.

```bash
M=configs/envelope_matching_tuning/manifest.txt

# 1. Tune every search config: one 'atomloss tune' process per config, --jobs at a time, each
#    with --workers decode processes (jobs x workers = the cores to use). The values files go to
#    results/tuning/envelope_matching_tuning/..., with a log next to each.
uv run atomloss tune $M --decoder envelope_matching --values-dir results/tuning --jobs 4 --workers 16 --dry-run
uv run atomloss tune $M --decoder envelope_matching --values-dir results/tuning --jobs 4 --workers 16

# 2. Collect the complete values files into the weights table (exit 2 lists configs still missing).
uv run atomloss tune $M --decoder envelope_matching --values-dir results/tuning --collect-only \
    --table specs/tables/envelope_matching_weights.toml --table-keys search,variant,composition

# 3. Write the weights into the Envelope-Matching configs of the four campaigns.
uv run atomloss gen --force specs/{near_threshold,large_distance,medium_error_rate,small_error_rate}.toml
uv run atomloss gen --check specs/*.toml

# 4. Run the Envelope-Matching configs, and plot the tuned weights.
uv run atomloss batch configs/near_threshold/envelope_matching configs/large_distance \
    configs/medium_error_rate/matching configs/small_error_rate/matching
uv run python figures/best_hyperparams.py
```

The tuned Envelope-Matching decoder of the `envelope_bp` campaign (`main/`, `z_graph/`) reads the
`large_distance` search of Mid-SWAP (d = 5, 7, 9) the same way: add `specs/envelope_bp.toml` to
step 3 and `configs/envelope_bp/main configs/envelope_bp/z_graph` to step 4. Its
`envelope_matching_default` decoder has fixed weights and reads no table.

`envelope_matching_tuning` has one config per search, variant (`swap`, `mid_swap`,
`transversal`) and composition, each at one p (`tables/envelope_matching_tuning_points.toml`),
tagged `search`, `variant` and `composition` for `--table-keys` (`tests/unit/test_gen_specs.py`
checks that the campaigns' lookups find what such a table holds). A rerun of step 1 skips the
complete values files and resumes the others. Given `--table ... --table-keys ...`, step 1 also
writes the table when it finishes, so steps 1 and 2 can be one command; `--collect-only` writes the
table from the values files alone. `atomloss gen --force` overwrites only the configs that differ
from their spec, here the Envelope-Matching configs whose weights changed.

## Tables

| File | Written by | Content |
|---|---|---|
| `tables/<campaign>_grids.toml` | fixed data, not regenerated | the exact p grids of the campaign |
| `tables/envelope_matching_tuning_points.toml` | by hand | the p of each weight search config |
| `tables/envelope_matching_weights.toml` | `atomloss tune ... --table` | tuned Envelope-Matching weights per search, variant, composition and distance |

A new campaign centred on thresholds fitted with
`atomloss plot threshold-vs-composition --table tables/thresholds.toml` (one config per decoder,
grids normalised per composition):

```toml
[tables]
thresholds = "tables/thresholds.toml"

[base]
sweep.p = { center = { lookup = "thresholds", key = ["{decoder}", "{variant}", "{composition}"], select = "pc" }, offsets = [-2, -1, 0, 1, 2], step = 0.0008, normalize = "composition" }
```

gives `p_k = pc + k * 0.0008 / (X' + Y/2)`, the spacing of the paper's grids (`X'` = X or 1e-8).
