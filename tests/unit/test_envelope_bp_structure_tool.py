"""tools/envelope_bp_structure.py on small memory and transversal-CNOT configs: the counts agree
with the circuit and the prepared decoders, and the cycle report matches a brute-force search."""

from __future__ import annotations

import importlib.util
import itertools
import json
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import tomli_w

from atomloss.circuits import build_circuit
from atomloss.config import EnvelopeBPConfig, load_config
from atomloss.decoders.envelope_bp import prepare
from atomloss.decoders.problem import LossProblem

TOOL = Path(__file__).resolve().parents[2] / "tools" / "envelope_bp_structure.py"
EBP = {"type": "envelope_bp", "kernel": "fast", "schedule": "layered", "iterations": 5}
EM = {"type": "envelope_matching", "weights": {"d3": [0.5, 0.5]}}


@cache
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("envelope_bp_structure", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw(experiment: str) -> dict[str, Any]:
    code: dict[str, Any] = {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]}
    tag = "Z_0"
    obs = ""
    if experiment == "transversal":
        code |= {"experiment": "TRANSVERSAL_CNOT", "bases": ["Z", "Z"], "cnot_pairs": [[0, 1]]}
        tag, obs = "Z_1", "Z_1"
    return {
        "schema": "atomloss/1",
        "code": code,
        "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
        | {"loss": 0.25, "idle_loss": 0.25, "herald_flip": 0.25},
        "sweep": {"distances": [3], "p": [0.01]},
        "sampling": {"seed": 1},
        "decoders": {
            "ebp": EBP | {"observable": obs, "matching_detectors": [tag]},
            "em": EM | {"detectors": [tag], "observable": obs},
        },
    }


@pytest.mark.parametrize("experiment", ["memory", "transversal"])
def test_structure_report(experiment: str, tmp_path: Path) -> None:
    path = tmp_path / "cfg.toml"
    path.write_text(tomli_w.dumps(raw(experiment)))
    out = tmp_path / "out.json"
    assert tool().main([str(path), "--json", str(out)]) == 0
    (s,) = json.loads(out.read_text())["configs"][str(path)]
    cfg = load_config(path)
    (point,) = cfg.points()
    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    bcfg = cfg.decoders["ebp"]
    assert isinstance(bcfg, EnvelopeBPConfig)
    problem = LossProblem.build(bundle, bcfg.detectors, bcfg.observable)
    prep = prepare(problem, bcfg)
    assert prep.graph is not None and prep.projection is not None
    c, mg, f, cy, em = s["circuit"], s["merged"], s["factors"], s["cycles"], s["envelope_matching"]
    assert c["detectors"] == bundle.num_detectors == sum(c["detectors_by_tag_set"].values())
    assert sum(c["detectors_by_tag"].values()) >= c["detectors"]
    assert c["measurements"] == problem.num_measurements and c["loss_sites"] == problem.num_loss
    assert mg["variables"] == prep.graph.num_var == mg["mechanisms"] + mg["rows_without_mechanism"]
    assert mg["tanner_edges"] == len(prep.graph.var_det)
    assert s["projection"]["variables_split"] == prep.projection.num_split
    assert f["measurements_with_classes"] == f["nonnull_classes"]["n"]
    assert em["own_flip_contributions"] <= em["measurements_whose_flip_touches_the_graph"]
    if experiment == "transversal":
        assert em["rows_split_by_patch"] > 0 and s["projection"]["variables_split"] > 0
    # cycles: brute force over the row variables of every multirow factor
    graph, inst = prep.graph, prep.instance
    dets = [
        set(graph.var_det[graph.var_ptr[v] : graph.var_ptr[v + 1]].tolist())
        for v in range(graph.num_var)
    ]
    four = multirow = 0
    for m in range(inst.num_measurements):
        rows = inst.meas_rows[inst.meas_row_ptr[m] : inst.meas_row_ptr[m + 1]].tolist()
        if len(rows) < 2:
            continue
        multirow += 1
        vs = {int(graph.env_var[g]) for g in rows}
        four += any(dets[a] & dets[b] for a, b in itertools.combinations(sorted(vs), 2))
    assert cy["factors_with_2plus_rows"] == multirow == f["factors_with_2plus_rows"]
    assert cy["shortest_cycle_through_factor"].get("4", 0) == four
    assert sum(cy["shortest_cycle_through_factor"].values()) == multirow
