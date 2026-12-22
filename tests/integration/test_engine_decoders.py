"""The engine with real decoders (``atomloss.decoders``) on ``configs/examples/quick.toml``."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from atomloss.circuits import build_circuit
from atomloss.config import load_config
from atomloss.loss import LossSampler
from atomloss.results import DecoderStats, ResultFile
from atomloss.sim.engine import EngineOptions, run_config
from atomloss.sim.plan import LoopSchedule
from atomloss.sim.seeds import block_seed

pytest.importorskip("atomloss.decoders.naive_matching")

QUICK = Path(__file__).parents[2] / "configs" / "examples" / "quick.toml"


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def need_gurobi() -> None:
    """Skip unless a Gurobi environment can start here (gurobipy and a license for this host),
    checked in a subprocess as the engine does, so this process holds no Gurobi state."""
    pytest.importorskip("gurobipy")
    from atomloss.sim.engine import gurobi_unavailable

    reason = gurobi_unavailable()
    if reason is not None:
        pytest.skip(f"Gurobi unavailable: {reason}")


def naive_config():
    cfg = load_config(QUICK)
    naive = cfg.decoders["naive"]  # Z_0 detectors
    unfiltered = dataclasses.replace(naive, detectors=())
    return dataclasses.replace(cfg, decoders={"naive": naive, "naive_all": unfiltered})


def direct_stats(cfg, label: str) -> dict[tuple[int, int], DecoderStats]:
    """Sample every block of every loop and decode it with the prepared decoder directly."""
    from atomloss.decoders.problem import LossProblem
    from atomloss.decoders.registry import prepare_decoder

    dcfg = cfg.decoders[label]
    out = {}
    m = cfg.sampling.shots_per_pattern
    for pt in cfg.points():
        bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
        problem = LossProblem.build(bundle, dcfg.detectors, dcfg.observable)
        session = prepare_decoder(problem, dcfg).open()
        sampler = LossSampler(bundle.circuit, pt.noise.herald_flip)
        schedule = LoopSchedule(cfg.stopping, m, cfg.sampling.block_patterns)
        stats = DecoderStats(m=m)
        k = 0
        while True:
            plan = schedule.plan(k)
            assert plan is not None
            for b, n in enumerate(plan.block_sizes()):
                batch = sampler.sample(n, m, block_seed(cfg.sampling.seed, pt.d, pt.p, k, b))
                res = session.decode(batch)
                fail = res.pred != batch.obs_bool()[:, problem.obs_index]
                stats.add_chunk(batch.errors_per_pattern(fail), res.status, 0.0)
            k += 1
            if stats.errors >= cfg.stopping.min_errors or schedule.plan(k) is None:
                break
        out[(pt.d, pt.p_index)] = stats
    return out


def test_naive_matching_on_quick_config(tmp_path: Path, cache_dir: Path) -> None:
    cfg = naive_config()
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    r1 = run_config(cfg, config_path=QUICK, out=tmp_path / "a.json", workers=1, options=options)
    r4 = run_config(cfg, config_path=QUICK, out=tmp_path / "b.json", workers=4, options=options)
    assert r1.status == r4.status == "done"
    for label in ("naive", "naive_all"):
        want = direct_stats(cfg, label)
        for a, b in zip(r1.points, r4.points, strict=True):
            sa, sb = a.decoders[label], b.decoders[label]
            assert dataclasses.replace(sa, decode_seconds=0.0) == want[a.key]
            assert dataclasses.replace(sb, decode_seconds=0.0) == want[b.key]
            assert 0.0 < sa.ler < 0.5
    for a, b in zip(r1.points, r4.points, strict=True):
        assert a.paired == b.paired
        assert a.extra["decoder_kind"] == {"naive": "matching", "naive_all": "matching"}
    # More noise, more logical errors.
    assert r1.points[1].decoders["naive"].ler > r1.points[0].decoders["naive"].ler
    np.testing.assert_equal(r1.points[0].circuit["num_detectors"], 76)


def test_preparation_starts_no_gurobi_env_and_no_thread(cache_dir: Path) -> None:
    """Workers are forked after preparation: the parent must not hold a Gurobi Env or a thread."""
    import threading

    need_gurobi()
    from atomloss.decoders import gurobi
    from atomloss.sim.engine import RegistryPreparer

    cfg = load_config(QUICK)
    pt = cfg.points()[0]
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    preparer = RegistryPreparer()
    for label, dcfg in cfg.decoders.items():
        prepared = preparer(label, bundle, dcfg, map_fn=map)
        assert prepared.kind == ("milp" if label == "mle" else "matching")
    assert gurobi._ENV.env is None  # pyright: ignore[reportPrivateUsage]
    assert threading.active_count() == 1


def test_unmatched_shots_are_counted_in_results(tmp_path: Path, cache_dir: Path) -> None:
    """Pure loss: the loss-free DEM of Naive Matching is empty, so every shot with a detection
    event has no perfect matching; the result counts them (Status.UNMATCHED)."""
    cfg = load_config(
        {
            "schema": "atomloss/1",
            "code": {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
            "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.0)
            | {"loss": 1.0, "idle_loss": 0.5, "herald_flip": 0.0},
            "sweep": {"distances": [3], "p": [0.01]},
            "sampling": {"seed": 3, "block_patterns": 256},
            "stopping": {"min_errors": 0, "first_loop_shots": 1000, "max_shots": 1000},
            "decoders": {"naive": {"type": "naive_matching", "detectors": ["Z_0"]}},
        }
    )
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    result = run_config(cfg, config_path=None, out=tmp_path / "u.json", workers=2, options=options)
    stats = result.points[0].decoders["naive"]
    assert stats.shots == 1000 and 0 < stats.unmatched < 1000
    assert (
        ResultFile.load(tmp_path / "u.json").points[0].decoders["naive"].unmatched
        == stats.unmatched
    )


def test_pattern_limit_fails_only_that_decoder(tmp_path: Path, cache_dir: Path) -> None:
    """Envelope-MLE on ROTATED memory exceeds its loss-pattern limit at preparation: that decoder
    fails with the error in the result, Naive Matching decodes the point as usual. Needs gurobipy:
    the limit is reached inside the MILP decoder's preparation, after its Gurobi check."""
    import warnings

    need_gurobi()
    from atomloss.config import ConfigWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConfigWarning)
        cfg = load_config(
            {
                "schema": "atomloss/1",
                "code": {"variant": "ROTATED"},
                "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
                | {"loss": 0.25, "idle_loss": 0.25, "herald_flip": 0.25},
                "sweep": {"distances": [3], "p": [0.01]},
                "sampling": {"seed": 3, "block_patterns": 256},
                "stopping": {"min_errors": 0, "first_loop_shots": 500, "max_shots": 500},
                "decoders": {"naive": {"type": "naive_matching"}, "mle": {"type": "envelope_mle"}},
            }
        )
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    result = run_config(cfg, config_path=None, out=tmp_path / "r.json", workers=2, options=options)
    [pt] = result.points
    assert pt.status == "failed" and result.status == "failed"
    assert "PatternLimitError" in pt.extra["decoder_errors"]["mle"]
    assert pt.extra["decoder_status"] == {"naive": "done", "mle": "failed"}
    assert pt.decoders["naive"].shots == 500 and pt.decoders["mle"].shots == 0


def test_milp_decoder_without_gurobi_fails_alone(
    tmp_path: Path, cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a usable Gurobi (here: a failing license check), Envelope-MLE fails at preparation
    in the scheduler instead of in every worker task, so Naive Matching still runs the point."""
    from atomloss.sim import engine

    monkeypatch.setattr(engine, "_GUROBI_CHECK", "raise SystemExit('no Gurobi license here')")
    engine.gurobi_unavailable.cache_clear()
    monkeypatch.setattr(engine, "gurobi_unavailable", engine.gurobi_unavailable.__wrapped__)
    cfg = load_config(QUICK)
    assert set(cfg.decoders) == {"naive", "mle"}
    point = cfg.points()[:1]
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    out = tmp_path / "r.json"
    result = run_config(cfg, config_path=QUICK, out=out, workers=2, points=point, options=options)
    (pt,) = result.points
    assert pt.status == "failed" and pt.extra["decoder_status"]["mle"] == "failed"
    assert "no Gurobi license here" in pt.extra["decoder_errors"]["mle"]
    want = direct_stats(
        dataclasses.replace(cfg, decoders={"naive": cfg.decoders["naive"]}), "naive"
    )
    assert dataclasses.replace(pt.decoders["naive"], decode_seconds=0.0) == want[pt.key]
