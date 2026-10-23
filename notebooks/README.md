# Notebooks

Tutorials that run the library through its Python API.

| Notebook | Contents | Needs | Run time |
|---|---|---|---|
| [`01_quickstart`](01_quickstart.ipynb) | Build a config from a dict (`atomloss.config`), run one d = 3 point with 2,000 shots on 4 workers (`atomloss.sim.run_config`), read the result file: LER and 95 % interval of all five decoders on the same shots, paired ratios and McNemar's test, a plot with `atomloss.plotting` | Gurobi license (Envelope-MLE, Average-MLE) | ~15 s |
| [`02_circuits_and_loss`](02_circuits_and_loss.ipynb) | The circuit bundle of a config point, a Crumble link, timeline and detector-slice SVGs of one round, the loss-site table; a loss pattern: dropped gates, randomized and heralded measurements, its DEM against the loss-free DEM (modulo the random detectors); `LossSampler` herald and detector statistics, checked against the exact DEM of a fixed pattern; decoding with Naive and Marginal-Matching | — | ~5 s |
| [`03_analysis`](03_analysis.ipynb) | The `medium_error_rate` and `near_threshold` campaigns of a results root: loading, describing and selecting records, per-round rates, effective distances, threshold collapse and threshold against η, Envelope-MLE / Average-MLE ratios (paired, with McNemar's test, when both decoders are in one file), the configuration cube | a results root with both campaigns | ~5 s |

## Running them

The project environment provides the kernel (`ipykernel`, from the `notebook` extra):

```bash
uv sync --all-extras
uv run --with jupyterlab jupyter lab notebooks/   # or open them in VS Code with .venv/bin/python
```

The notebooks write to `out/` in their working directory (`notebooks/out/` when opened from
Jupyter). `03_analysis` reads the results root `$ATOMLOSS_RESULTS` (default: `results/` of this
repository), organised by campaign as `atomloss batch` writes it (`results/<campaign>/...`,
mirroring `configs/`). It uses the Envelope-MLE and Average-MLE runs of the `medium_error_rate`
and `near_threshold` campaigns and selects records by column, so any layout below a campaign
directory works. Those runs are the whole MILP part of two paper campaigns (250 configs decoded
with Gurobi), a cluster-sized job: `--estimate` prints its core-hours, and an existing results
root can be used instead through `$ATOMLOSS_RESULTS`:

```bash
uv run atomloss batch configs/medium_error_rate/milp configs/near_threshold/{envelope,average}_mle --estimate
uv run atomloss batch configs/medium_error_rate/milp configs/near_threshold/{envelope,average}_mle
ATOMLOSS_RESULTS=/path/to/results uv run --with jupyterlab jupyter lab notebooks/   # another root
```

## Conventions

- Notebooks are committed with their outputs cleared (the tests check it).
- Figures of `atomloss.plotting` are built without pyplot; `%matplotlib inline` displays a figure
  that is the value of a cell. The paper style is switched on with `qp.style.use_paper()`.
- `tests/integration/test_notebooks.py` checks the structure of every notebook (default suite) and
  executes them (`slow`; `01_quickstart` is also `gurobi`):

  ```bash
  uv run --offline pytest -m slow tests/integration/test_notebooks.py
  ```

  Each notebook runs top to bottom in a fresh kernel with `MPLBACKEND=Agg`, a temporary decoder
  cache and a temporary working directory shared in file order; `03_analysis` runs on a small
  synthetic results root written by the test. An error, any output on stderr or more than 2
  minutes per notebook fails the test.
