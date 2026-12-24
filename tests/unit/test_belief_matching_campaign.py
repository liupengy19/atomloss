"""Keep the operating points and both BP controls aligned with the published EM rule."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from atomloss.config import EnvelopeBPConfig, EnvelopeMatchingConfig, EnvelopeMLEConfig
from atomloss.config.spec import expand, load_spec

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "specs/belief_matching.toml"
POINTS = {
    "memory": {1.0: 0.020, 0.8: 0.0131, 0.5: 0.008},
    "transversal": {1.0: 0.012, 0.8: 0.0072, 0.5: 0.005},
}
HIGHER = {1.0: 0.026, 0.8: 0.0155, 0.5: 0.0095}


def test_paired_operating_points() -> None:
    seen: Counter[str] = Counter()
    for _, config in expand(load_spec(SPEC)):
        tags = config.meta.tags
        study, circuit, eta = str(tags["study"]), str(tags["circuit"]), float(tags["loss_share"])
        cnot = circuit == "transversal"
        target = "Z_1" if cnot else "Z_0"
        assert config.sampling.seed == 1001
        assert config.sampling.shots_per_pattern == 2
        assert config.sampling.block_patterns == 4096
        assert config.code.rounds_per_distance == 3
        assert config.runtime.save_shots
        pts = config.points()
        seen[study] += len(pts)
        if study in {"near", "tail"}:
            near = study == "near"
            s = config.stopping
            assert (s.min_loops, s.min_errors) == ((5, 1500) if near else (1, 500))
            assert (s.first_loop_shots, s.growth, s.max_loop_shots, s.max_shots) == (
                2000,
                1.5,
                50000,
                1000000,
            )
        else:
            rates = HIGHER if study.startswith("higher") else POINTS[circuit]
            assert {pt.p for pt in pts} == {rates[eta]}
            budget = 24576 if study == "higher_large" else 100000
            assert config.stopping.min_errors == 0
            assert config.stopping.max_shots == config.stopping.first_loop_shots == budget
        bp = EnvelopeBPConfig(
            observable=target,
            matching_detectors=(target,),
            iterations=5,
            kernel="fast",
            schedule="layered",
            average_from=1,
        )
        expected = {}
        if study not in {"milp", "unflagged"}:
            expected["ebp_rt_av1"] = bp
            expected["em_pub"] = EnvelopeMatchingConfig(
                observable=target,
                detectors=(target,),
                zero_own_flip=True,
                weights=dict.fromkeys(config.sweep.distances, (0.25, 0.5)),
            )
        if study == "fixed":
            assert config.sweep.distances == ((3, 5, 7, 9, 11, 13) if cnot else (5, 7, 9, 11, 13))
            expected["ebp_or_rt_av1"] = replace(bp, exactly_one=False)
            if cnot:
                expected["ebp_z1_rt_av1"] = replace(bp, detectors=(target,))
        if study == "unflagged":
            assert not cnot and config.sweep.distances == (5, 7, 9)
            expected["ebp_rt_av1_uf"] = replace(bp, unflagged_factors=True)
        if study == "milp" or study.startswith("higher"):
            assert not cnot or (study == "milp" and config.sweep.distances == (3, 5, 7, 9, 11))
            expected["envelope_mle"] = EnvelopeMLEConfig(
                observable=target, mip_gap=0.001, time_limit=60.0
            )
        assert dict(config.decoders) == expected
    assert seen == {
        "fixed": 33,
        "milp": 30,
        "unflagged": 9,
        "higher": 9,
        "higher_large": 6,
        "tail": 66,
        "near": 288,
    }
