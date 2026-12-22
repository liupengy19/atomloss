# Optional in-place updates for PyMatching 2.4.0

[The patch](pymatching-2.4.0.patch) adds `Matching.set_edge_weights(weights, observables)`
for repeated decoding of a fixed graph. It implements the interface used by
[PairMatcher](../../src/atomloss/decoders/envelope_bp/matcher.py). This implementation
was written for the release. The original local patch used in the archived BMPE
timings was unavailable. The two builds may have different runtimes.

## Build and test

Run these commands from the atomloss repository root on Linux with git, uv and
a C++20 compiler. The [build script](../../tools/build_pymatching.py) runs in
an isolated Python 3.13 environment. It downloads the PyMatching source from
`uv.lock` and the Stim and GoogleTest revisions pinned by PyMatching. It checks
the three SHA-256 digests before extracting the archives and building the wheel.
Use `--jobs 2` to limit memory use on smaller machines.

```bash
uv run --script tools/build_pymatching.py
UV_PROJECT_ENVIRONMENT=scratch/venv-inplace uv sync --locked
py=scratch/venv-inplace/bin/python
uv pip install --python "$py" --no-deps --reinstall scratch/wheels/pymatching-2.4.0+atomloss.1-*.whl
"$py" -c 'import pymatching as pm; print(pm.__version__); assert hasattr(pm.Matching, "set_edge_weights")'
"$py" -m pytest -n0 -q tests/unit/test_pymatching_patch.py tests/unit/test_envelope_bp_matcher.py
```

The project environment stays on stock PyMatching. Use `"$py"` or
`scratch/venv-inplace/bin/atomloss` directly for the patched build. Running
`uv sync` against that environment can restore the locked wheel.
Set `ATOMLOSS_PYMATCHING_IN_PLACE=0` to force graph reconstruction.

Check the selected backend from the Python environment you intend to benchmark.

<!-- runnable -->
```python
import pymatching
from atomloss.decoders.envelope_bp.matcher import in_place_available

print(pymatching.__version__, "in-place" if in_place_available() else "rebuild")
```

## Compare the two paths

Choose an idle CPU available to the process. The example uses CPU 4.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
py=scratch/venv-inplace/bin/python
taskset -c 4 "$py" tools/time_belief_matching.py configs/belief_matching/fixed/memory/p0.0_l1.0.toml \
    --d 9 --decoder compare --comparison-csv scratch/memory-d9.csv
```

The timing program alternates which path runs first, checks all predictions
against the batch decoder and the other path, and verifies that the in-place
session used one graph. Speedup is the median rebuild time divided by the median
in-place time for the full BMPE decoder. Timing includes BP and matching.
The optional CSV stores the individual run means and both medians.

## API and scope

Pass one finite real weight and one integer flip flag (0 or 1) per edge in
`Matching.edges()` order. The atomloss buffers use contiguous `float64` and
`uint64` arrays. The graph must have one fault ID and no correlation rewrite
rules. Edge error probabilities stay unchanged. The public method checks the
inputs before modifying the graph.

The native update preserves neighbor order and uses the upstream weight scale,
rounding and signed-weight syndrome adjustments. It rewrites the two directions
of each edge, including the observable mask. A topology edit, explicit boundary
nodes or a cached shortest-path graph trigger a lazy rebuild. The BMPE projection
uses a virtual boundary. PairMatcher checks edge order at construction and
builds a separate graph for any shot that omits an edge.

The patch applies to [PyMatching v2.4.0](https://github.com/oscarhiggott/PyMatching/tree/v2.4.0).
The [upstream license](LICENSE) covers PyMatching. The local wheel version is
`2.4.0+atomloss.1`.
