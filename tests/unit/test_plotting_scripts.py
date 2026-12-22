"""The figures/ scripts run on a synthetic results root in the layout of the ``specs/`` campaigns
(``<campaign>/<variant>/<composition>.json``, several decoders per file): they select records by
column, not by directory names. The script runs on the whole root are marked slow (about 10 s);
the solver_sensitivity checks on partial data use a root of their own. Every script names the
paper item it reproduces and its run command."""

from __future__ import annotations

import csv
import importlib
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss.analysis import collapse_model, ler_from_per_round, per_round_rate
from atomloss.results import ResultFile

FIGURES = Path(__file__).resolve().parents[2] / "figures"
COMPOSITIONS = {"p0.0_l1.0": 0.024, "p0.5_l0.5": 0.020, "p1.0_l0.0": 0.016}
MLE = ("envelope_mle", "average_mle")
MATCHING = ("envelope_matching", "marginal_matching")
SHOTS = 4000


def _worse(label: str) -> bool:
    return label in ("average_mle", "marginal_matching")


def near(pc: float) -> Callable[[str, int, float], float]:
    def rate(label: str, d: int, p: float) -> float:
        theta = np.array([pc - (0.001 if _worse(label) else 0.0), 1.2, 0.02, 0.6, 3.0])
        return float(ler_from_per_round(collapse_model(theta, p, d), 3 * d)[()])

    return rate


def low(gain: float) -> Callable[[str, int, float], float]:
    def rate(label: str, d: int, p: float) -> float:
        eps = min(0.3, 0.02 * gain * (1.5 if _worse(label) else 1.0) * (p / 0.012) ** ((d + 1) / 2))
        return float(ler_from_per_round(eps, 3 * d)[()])

    return rate


def config(
    variant: str,
    composition: str,
    decoders: Sequence[str],
    distances: Sequence[int],
    p: Sequence[float],
    experiment: str = "MEMORY",
    idle: bool = True,
) -> dict[str, Any]:
    cfg = config_dict(
        variant=variant,
        decoders=tuple(decoders),
        distances=tuple(distances),
        p=tuple(p),
        tags={"campaign": "synthetic", "composition": composition},
    )
    x, y = (float(v) for v in composition[1:].split("_l"))
    pauli = max(x, 1e-8)
    cfg["noise"] = {
        **dict.fromkeys(("reset", "gate1", "gate2", "measure"), pauli),
        "idle_pauli": pauli if idle else 0.0,
        "loss": y / 2,
        "idle_loss": y / 2 if idle else 0.0,
        "herald_flip": y / 2,
    }
    code = cfg["code"]
    if variant.startswith("METEOR") or experiment == "TELEPORTATION":
        code["x_order"], code["z_order"] = ["N0"], ["Z0"]
    if experiment == "TELEPORTATION":
        code["experiment"] = experiment
        del code["rounds_per_distance"]
    if experiment == "TRANSVERSAL_CNOT":
        code.update(experiment=experiment, cnot_pairs=[[0, 1]])
    for label in decoders:
        if label in MATCHING:
            patch = "Z_1" if experiment == "TRANSVERSAL_CNOT" else "Z_0"
            cfg["decoders"][label]["detectors"] = [patch]
            if experiment == "TRANSVERSAL_CNOT":
                cfg["decoders"][label]["observable"] = patch
    return cfg


def constant(rates: dict[str, float]) -> Callable[[str, int, float], float]:
    """Whole-circuit rate per decoder label, independent of d and p."""
    return lambda label, d, p: rates[label]


def mle_labels(**labels: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Decoder tables of Envelope-MLE labels (``envelope_mle_60s={"time_limit": 60.0}``)."""
    return {label: {"type": "envelope_mle", **settings} for label, settings in labels.items()}


SOLVER = mle_labels(
    envelope_mle_60s={"envelope": "pauli", "time_limit": 60.0},
    envelope_mle_300s={"envelope": "pauli", "time_limit": 300.0},
)
SOLVER_RATES = constant({"envelope_mle_60s": 0.44, "envelope_mle_300s": 0.45})


def solver_config(composition: str, *labels: str) -> dict[str, Any]:
    """A solver_sensitivity config with the ``labels`` of :data:`SOLVER` (default: both)."""
    cfg = config("MIDSWAP", composition, MLE, (9,), (0.040, 0.042, 0.044))
    cfg["decoders"] = {label: SOLVER[label] for label in labels or SOLVER}
    return cfg


def time_limited(label: str, hits: int) -> Callable[[ResultFile], None]:
    def edit(result: ResultFile) -> None:
        for pt in result.points:
            pt.decoders[label].solver_timeouts = hits

    return edit


def write_root(root: Path) -> Path:
    seed = 100
    low_p = (0.008, 0.009, 0.010, 0.011, 0.012)

    def put(
        path: str,
        cfg: dict[str, Any],
        rate: Callable[[str, int, float], float],
        edit: Callable[[ResultFile], None] | None = None,
    ) -> None:
        nonlocal seed
        seed += 1
        result = simulate(cfg, rate, SHOTS, seed)
        if edit is not None:
            edit(result)
        write(result, root / path)

    for comp, pc in COMPOSITIONS.items():
        grid = tuple(np.linspace(pc - 0.004, pc + 0.004, 5))
        gain = {"p0.0_l1.0": 0.5, "p0.5_l0.5": 1.0, "p1.0_l0.0": 2.0}[comp]
        for v in ("SWAP", "MIDSWAP"):
            put(
                f"near_threshold/{v}/{comp}.json",
                config(v, comp, MLE, (5, 7, 9), grid),
                near(pc),
            )
            put(
                f"near_threshold/m/{v}/{comp}.json",
                config(v, comp, MATCHING, (5, 7, 9), grid),
                near(pc),
            )
            put(
                f"large_distance/{v}/{comp}.json",
                config(v, comp, MATCHING, (3, 5, 7), low_p),
                low(gain),
            )
        for v in ("SWAP", "MIDSWAP", "METEOR", "METEORSWAP"):
            put(
                f"medium_error_rate/{v}/{comp}.json",
                config(v, comp, MLE, (3, 5, 7, 9), low_p),
                low(gain),
            )
        for idle in (True, False):
            name = "teleportation" if idle else "teleportation_no_idling"
            put(
                f"near_threshold/{name}/{comp}.json",
                config("ROTATED", comp, MLE, (5, 7), grid, "TELEPORTATION", idle),
                near(pc),
            )
            put(
                f"small_error_rate/{name}/{comp}.json",
                config("ROTATED", comp, MLE, (3, 5, 7), low_p, "TELEPORTATION", idle),
                low(gain),
            )
        put(
            f"near_threshold/transversal/{comp}.json",
            config("MIDSWAP", comp, MATCHING, (5, 7, 9), grid, "TRANSVERSAL_CNOT"),
            near(pc),
        )
        put(
            f"small_error_rate/transversal/{comp}.json",
            config("MIDSWAP", comp, MATCHING, (3, 5, 7), low_p, "TRANSVERSAL_CNOT"),
            low(gain),
        )
    for v in ("SWAP", "MIDSWAP"):
        put(
            f"small_error_rate/{v}/p0.0_l1.0_d11.json",
            config(v, "p0.0_l1.0", MLE, (11,), low_p),
            low(0.5),
        )
        put(
            f"distance_scaling/{v}/p0.1_l0.9.json",
            config(v, "p0.1_l0.9", MLE, (3, 5, 7, 9), (0.012,)),
            low(1.0),
        )
    write_ablations(put)
    (root / "weights.toml").write_text(WEIGHTS)
    (root / "no_weights.toml").write_text("\n".join(WEIGHTS.splitlines()[:2]))
    return root


# Envelope-Matching weights of two tuned searches (only large_distance is drawn).
WEIGHTS = """\
schema = "atomloss.weights/1"
keys = ["search", "variant", "composition"]

[large_distance.swap."p0.0_l1.0"]
d13 = { w_time = 0.2, w_space = 0.3 }

[large_distance.swap."p0.5_l0.5"]
d11 = { w_time = 0.1, w_space = 0.4 }
d13 = { w_time = 0.3, w_space = 0.5 }

[large_distance.mid_swap."p0.0_l1.0"]
d13 = { w_time = 0.25, w_space = 0.45, p = 0.03, shots = 1000, errors = 12 }

[near_threshold.swap."p0.0_l1.0"]
d13 = { w_time = 0.9, w_space = 0.9 }
"""


def write_ablations(put: Callable[..., None]) -> None:
    """The configuration cube, reset/measurement, envelope, solver and order campaigns."""
    for v in ("SWAP", "MIDSWAP", "METEOR", "METEORSWAP"):
        better = 0.5 if v in ("MIDSWAP", "METEOR") else 1.0
        put(
            f"configuration_cube/{v}/p0.0_l1.0.json",
            config(v, "p0.0_l1.0", MLE, (9, 11), (0.02,)),
            constant({"envelope_mle": 0.02 * better, "average_mle": 0.06 * better}),
        )
    for v in ("SWAP", "MIDSWAP", "ROTATED"):
        for x in (0.0, 1.0, 2.0):
            cfg = config_dict(
                variant=v,
                decoders=("naive_matching",),
                distances=(5, 7),
                p=(0.007, 0.008),
                tags={"campaign": "reset_measurement", "measure": f"m{x}"},
                rounds_per_distance=1,
            )
            cfg["code"].update(x_order=["N0"], z_order=["Z0"])
            cfg["noise"] = {
                **dict.fromkeys(("idle_pauli", "loss", "idle_loss", "herald_flip"), 0.0),
                "reset": 2.0 - x,
                "gate1": 1.0,
                "gate2": 1.0,
                "measure": x,
            }
            put(
                f"reset_measurement/{v}/m{x}.json",
                cfg,
                constant({"naive_matching": 0.02 + x / 100}),
            )
    for v in ("SWAP", "MIDSWAP"):
        cfg = config_dict(
            variant=v,
            distances=(5, 7),
            p=(0.007, 0.008, 0.009),
            tags={"campaign": "envelope_ablation"},
            rounds_per_distance=1,
        )
        cfg["decoders"] = mle_labels(
            envelope_mle_pauli={"envelope": "pauli"},
            envelope_mle_remove_gates={"envelope": "remove_gates"},
        )
        cfg["noise"] = {
            **dict.fromkeys(("reset", "gate1", "gate2", "measure"), 1e-11),
            **dict.fromkeys(("idle_pauli", "idle_loss", "herald_flip"), 0.0),
            "loss": 2.0,
        }
        put(f"envelope_ablation/{v}.json", cfg, low(1.0))
    for comp in ("p0.0_l1.0", "p0.1_l0.9"):
        put(
            f"solver_sensitivity/{comp}.json",
            solver_config(comp),
            SOLVER_RATES,
            time_limited("envelope_mle_60s", 2),
        )
    for orders, x_order, z_order in (
        ("fixed", ["N0"], ["Z0"]),
        ("alternating", ["N0", "N3"], ["Z0", "Z3"]),
    ):
        for comp in ("p0.0_l1.0", "p0.5_l0.5"):
            cfg = config("METEOR", comp, ("average_mle",), (3, 5), (0.02, 0.022, 0.024, 0.026))
            cfg["code"].update(x_order=x_order, z_order=z_order)
            gain = 1.4 if orders == "fixed" else 1.0
            put(
                f"order_ablation/meteor/{orders}/{comp}.json",
                cfg,
                constant({"average_mle": 0.05 * gain}),
            )


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_root(tmp_path_factory.mktemp("campaigns"))


def script(name: str) -> Any:
    if str(FIGURES) not in sys.path:
        sys.path.insert(0, str(FIGURES))
    return importlib.import_module(name)


THRESHOLDS = ["--jobs", "1", "--bootstrap", "0"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "extra", "expected"),
    [
        (
            "threshold_vs_composition",
            THRESHOLDS,
            [
                "envelope_mle_vs_average_mle_threshold.png",
                "envelope_matching_vs_marginal_matching_threshold.png",
                "thresholds.toml",
                "threshold_vs_composition.csv",
            ],
        ),
        (
            "collapse",
            THRESHOLDS,
            ["collapse_envelope_mle_mid_swap_p0.0_l1.0.png", "collapse.csv"],
        ),
        (
            "effective_distance",
            [],
            [
                "envelope_mle_vs_average_mle_distance.png",
                "envelope_mle_vs_average_mle_distance_avg.png",
                "envelope_mle_vs_average_mle_distance_all_loss.png",
                "envelope_matching_vs_marginal_matching_distance.png",
                "effective_distance.csv",
                "relative_distance.csv",
            ],
        ),
        ("distance_scaling", [], ["distance_scaling_p0.1_l0.9.png", "distance_scaling_ratio.csv"]),
        (
            "combined_decoders",
            THRESHOLDS,
            [
                "envelope_mle_vs_average_mle_combined.png",
                "envelope_mle_vs_average_mle_ratios.png",
                "envelope_matching_vs_marginal_matching_combined.png",
                "envelope_matching_vs_marginal_matching_ratios.csv",
            ],
        ),
        (
            "teleportation",
            THRESHOLDS,
            ["teleportation_combined.png", "teleportation_threshold.png", "teleportation.csv"],
        ),
        (
            "transversal",
            THRESHOLDS,
            ["transversal_combined.png", "transversal_distance_all_loss.png", "transversal.csv"],
        ),
        (
            "configuration_cube",
            [],
            [
                "configuration_cube.png",
                "configuration_cube_d9_pure_loss.png",
                "configuration_cube.csv",
            ],
        ),
        (
            "decoder_schedule_ablation",
            [],
            ["decoder_schedule_ablation_pure_loss.png", "decoder_schedule_ablation.csv"],
        ),
        (
            "configuration_panels",
            [],
            ["configuration_panels_all_loss.png", "configuration_panels_relative_distance.png"],
        ),
        ("reset_measurement", [], ["reset_measurement.png", "reset_measurement.csv"]),
        ("reset_measurement", ["--distance", "9"], []),  # no such point: skipped
        (
            "envelope_ablation",
            [],
            [
                "envelope_ablation.png",
                "envelope_ablation.csv",
                "envelope_ablation_fits.csv",
                "envelope_ablation_ratio.csv",
            ],
        ),
        (
            "best_hyperparams",
            ["--weights", "{root}/weights.toml"],
            ["best_hyperparams.png", "best_hyperparams.csv"],
        ),
        ("best_hyperparams", ["--weights", "{root}/no_weights.toml"], []),  # empty: skipped
        ("solver_sensitivity", [], ["solver_sensitivity.csv", "solver_sensitivity.tex"]),
        ("order_ablation", ["--p-index", "1"], ["order_ablation.png", "order_ablation.csv"]),
        ("timeouts", [], ["timeouts.csv"]),
        ("ablation_table", THRESHOLDS, ["ablation_table.csv", "ablation_table.tex"]),
    ],
)
def test_script_runs(
    root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    extra: list[str],
    expected: list[str],
) -> None:
    out = tmp_path / "out"
    extra = [arg.format(root=root) for arg in extra]
    argv = ["--results-root", str(root), "--out", str(out), "--format", "png", "--plain", *extra]
    assert script(name).main(argv) == 0
    written = sorted(p.name for p in out.iterdir()) if out.exists() else []
    assert set(expected) <= set(written), written
    if not expected:
        assert "skipped" in capsys.readouterr().err


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.slow
def test_script_numbers(root: Path, tmp_path: Path) -> None:
    def run(name: str, *extra: str) -> None:
        argv = ["--results-root", str(root), "--out", str(tmp_path), "--plain", *extra]
        assert script(name).main(argv) == 0

    run("solver_sensitivity")
    a, b = rows(tmp_path / "solver_sensitivity.csv")
    assert (a["decoder"], a["time_limit"], b["time_limit"]) == ("envelope_mle_60s", "60.0", "300.0")
    assert a["points"] == a["paired_points"] == "6" and a["time_limit_hits"] == "12"
    assert int(b["changed"]) > 0 and a["changed"] == ""
    assert int(b["net"]) == int(b["failures"]) - int(a["failures"])  # pairs cover every shot
    assert "Changed corrections & -- & $" in (tmp_path / "solver_sensitivity.tex").read_text()

    run("timeouts")
    by_key = {
        (r["campaign"], r["decoder"], r["variant"]): r for r in rows(tmp_path / "timeouts.csv")
    }
    swap = by_key[("near_threshold", "envelope_mle", "SWAP")]
    assert swap["points"] == "15" and swap["time_limited"] == "0"  # 3 mixes × 5 p, d = 9
    hits = by_key[("solver_sensitivity", "envelope_mle_60s", "MIDSWAP")]
    assert (hits["time_limited"], float(hits["fraction"])) == ("12", 12 / (6 * SHOTS))
    assert ("reset_measurement", "naive_matching", "SWAP") not in by_key  # MILP decoders only

    run("best_hyperparams", "--weights", str(root / "weights.toml"))
    drawn = rows(tmp_path / "best_hyperparams.csv")
    assert [(r["variant"], r["loss"], r["w_time"]) for r in drawn] == [
        ("swap", "0.5", "0.3"),
        ("swap", "1.0", "0.2"),
        ("mid_swap", "1.0", "0.25"),
    ]

    run("order_ablation")
    ratios = rows(tmp_path / "order_ablation.csv")
    assert {(r["composition"], r["d"]) for r in ratios} == {
        (c, d) for c in ("p0.0_l1.0", "p0.5_l0.5") for d in ("3", "5")
    }
    assert all(float(r["ratio_lo"]) < float(r["ratio"]) < float(r["ratio_hi"]) for r in ratios)
    # P_fixed / P_alternating: the synthetic fixed order fails 1.4 times as often.
    assert all(float(r["ratio"]) > 1.0 for r in ratios)
    for r in ratios:
        assert float(r["rate_fixed"]) == pytest.approx(int(r["E_fixed"]) / int(r["N_fixed"]))

    run("reset_measurement", "--distance", "5", "--p", "0.007")
    reset = rows(tmp_path / "reset_measurement.csv")
    assert [(r["variant"], r["x"]) for r in reset] == [
        (v, x) for v in ("SWAP", "MIDSWAP", "ROTATED") for x in ("0.0", "1.0", "2.0")
    ]
    for r in reset:
        x, ler, shots = float(r["x"]), float(r["ler"]), int(r["N"])
        assert float(r["reset"]) == 2.0 - x and r["rounds"] == r["d"] == "5"
        # The synthetic rate follows the measurement multiplier: 0.02 + x / 100 per circuit.
        q = 0.02 + x / 100
        assert abs(ler - q) < 4 * math.sqrt(q * (1 - q) / shots)
        assert float(r["eps"]) == pytest.approx(float(per_round_rate(ler, 5)))

    run("envelope_ablation")
    fits = rows(tmp_path / "envelope_ablation_fits.csv")
    assert sorted((r["d"], r["variant"], r["envelope"]) for r in fits) == sorted(
        (d, v, e)
        for d in ("5", "7")
        for v in ("SWAP", "MIDSWAP")
        for e in ("pauli", "remove_gates")
    )
    for r in fits:  # P ≈ 3d ε with ε ∝ p^((d+1)/2), a little flatter where P saturates
        assert r["points"] == "3"
        expected = (int(r["d"]) + 1) / 2
        assert float(r["slope"]) == pytest.approx(expected, abs=4 * float(r["slope_se"]))
    pairs = rows(tmp_path / "envelope_ablation_ratio.csv")
    assert len(pairs) == 12  # 2 variants × 2 d × 3 p
    for r in pairs:
        assert (r["a"], r["b"], r["paired"]) == (
            "envelope_mle_remove_gates",
            "envelope_mle_pauli",
            "true",
        )
        assert float(r["ratio"]) == pytest.approx(float(r["rate_a"]) / float(r["rate_b"]))

    run("ablation_table", *THRESHOLDS)
    entries = {
        (r["decoder_type"], r["variant"], r["quantity"]): r
        for r in rows(tmp_path / "ablation_table.csv")
    }
    assert set(entries) == {
        (t, v, q)
        for t in MLE
        for v in ("SWAP", "MIDSWAP")
        for q in ("pth_eta1", "pth_eta0.5", "deff_d9", "deff_d11")
    }
    for (decoder_type, _, quantity), r in entries.items():
        value, se = float(r["value"]), float(r["se"])
        assert 0.0 < se < math.inf and float(r["lo"]) < value < float(r["hi"])
        if r["kind"] == "threshold":  # the synthetic p_c in percent, 0.1 lower for Average-MLE
            pc = {"pth_eta1": 2.4, "pth_eta0.5": 2.0}[quantity]
            pc -= 0.1 if _worse(decoder_type) else 0.0
            assert value == pytest.approx(pc, abs=0.15) and r["at_bound"] == "false"
        else:  # per-round rates ∝ p^((d+1)/2)
            assert value == pytest.approx((int(r["at"]) + 1) / 2, abs=4 * se)
    assert "--" not in (tmp_path / "ablation_table.tex").read_text()


def test_solver_sensitivity_sums_the_points_of_both_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    both = simulate(solver_config("p0.0_l1.0"), SOLVER_RATES, SHOTS, 1)
    time_limited("envelope_mle_60s", 4)(both)
    write(both, tmp_path / "solver_sensitivity" / "p0.0_l1.0.json")
    only_a = solver_config("p0.1_l0.9", "envelope_mle_60s")
    write(simulate(only_a, SOLVER_RATES, SHOTS, 2), tmp_path / "solver_sensitivity" / "p0.1.json")
    out = tmp_path / "out"

    def run(*extra: str) -> str:
        argv = ["--results-root", str(tmp_path), "--out", str(out), *extra]
        assert script("solver_sensitivity").main(argv) == 0
        return capsys.readouterr().err

    assert "skipped solver_sensitivity (envelope_mle_30s)" in run("--b", "envelope_mle_30s")
    assert not out.exists()
    assert "leaves out 3 points of envelope_mle_60s only and 0" in run()
    a, b = rows(out / "solver_sensitivity.csv")
    assert (a["points"], b["points"], a["shots"]) == ("3", "3", str(3 * SHOTS))
    assert (a["time_limit_hits"], b["time_limit_hits"]) == ("12", "0")  # 3 points × 4
    assert int(b["net"]) == int(b["failures"]) - int(a["failures"])
    assert "Time-limit hits & $12$ & $0$ " in (out / "solver_sensitivity.tex").read_text()


def test_scripts_name_the_paper_item_and_the_command() -> None:
    for path in sorted(FIGURES.glob("[!_]*.py")):
        doc = script(path.stem).__doc__ or ""
        lines = doc.splitlines()
        assert any(line.startswith("Paper: ") for line in lines), path.name
        assert f"uv run --offline python figures/{path.name}" in doc, path.name


ENVELOPE_BP_STUDIES = {
    "main": {
        "envelope_matching": {"type": "envelope_matching", "detectors": ["Z_0"]},
        "envelope_matching_default": {"type": "envelope_matching", "detectors": ["Z_0"]},
        "envelope_bp": {"type": "envelope_bp"},
        "envelope_bp_or": {"type": "envelope_bp", "exactly_one": False},
        "envelope_bp_unflagged_factors": {"type": "envelope_bp", "unflagged_factors": True},
    },
    "relay": {
        "envelope_bp_it30": {"type": "envelope_bp", "iterations": 30},
        "envelope_bp_relay": {"type": "envelope_bp", "mode": "relay", "iterations": 30},
    },
    "mle": {"envelope_mle": {"type": "envelope_mle"}, "envelope_bp": {"type": "envelope_bp"}},
}
ENVELOPE_BP_RATES = {
    "envelope_matching": 0.05,
    "envelope_matching_default": 0.06,
    "envelope_bp": 0.03,
    "envelope_bp_or": 0.045,
    "envelope_bp_unflagged_factors": 0.03,
    "envelope_bp_it30": 0.03,
    "envelope_bp_relay": 0.029,
    "envelope_mle": 0.026,
}


def test_envelope_bp_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """figures/envelope_bp.py on a synthetic envelope_bp campaign (paired decoders per study),
    and with no results at all (skipped with a note)."""
    root = tmp_path / "root"
    for i, (study, decoders) in enumerate(ENVELOPE_BP_STUDIES.items()):
        for j, comp in enumerate(("p0.0_l1.0", "p0.2_l0.8")):
            cfg = config("MIDSWAP", comp, MLE, (5,) if study == "mle" else (5, 7), (0.02,))
            cfg["meta"]["tags"] |= {"campaign": "envelope_bp", "study": study}
            cfg["decoders"] = decoders
            result = simulate(cfg, constant(ENVELOPE_BP_RATES), 4000, 10 * i + j, m=2)
            write(result, root / "envelope_bp" / study / f"{comp}.json")
    out = tmp_path / "out"
    argv = ["--results-root", str(root), "--out", str(out), "--format", "png", "--plain"]
    assert script("envelope_bp").main(argv) == 0
    written = {p.name for p in out.iterdir()}
    assert {
        "envelope_bp_ler.png",
        "envelope_bp_ratio.png",
        "envelope_bp_ratios.csv",
        "envelope_bp_ablation.md",
        "envelope_bp_studies.md",
        "envelope_bp_runtime.md",
    } <= written
    ratios = rows(out / "envelope_bp_ratios.csv")
    main = [r for r in ratios if r["study"] == "main" and r["decoder"] == "envelope_bp"]
    assert len(main) == 4 and {r["reference"] for r in main} == {"envelope_matching"}
    assert all(r["paired"] == "true" and float(r["ratio_hi"]) < 1.0 for r in main)
    assert "skipped envelope_bp/z_graph" in capsys.readouterr().err
    assert "| p0.0_l1.0 |" in (out / "envelope_bp_ablation.md").read_text()
    empty = ["--results-root", str(tmp_path / "none"), "--out", str(tmp_path / "o2"), "--plain"]
    assert script("envelope_bp").main(empty) == 0
    assert "skipped envelope_bp" in capsys.readouterr().err
