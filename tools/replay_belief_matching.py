"""Build a paired.csv row from one-loop atomloss runs, preserving both replicas.

Use the fixed result as the first input. For MILP or unflagged-loss comparisons,
pass the corresponding result as --other. Higher-p runs contain all three decoders.
Only --retry permits starting Gurobi. The original results are always read-only.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, replace
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from belief_matching import BINS

from atomloss.circuits import build_circuit
from atomloss.config import (
    Config,
    EnvelopeMLEConfig,
    Point,
    config_from_dict,
    config_hash,
    load_config,
)
from atomloss.decoders.base import ShotInputs, Status, shot_inputs
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.results.io import load_result, shots_dir
from atomloss.results.schema import PairStats, PointResult, pair_key
from atomloss.sim.plan import LoopSchedule
from atomloss.sim.seeds import RNG_LAYOUT, block_seed
from atomloss.sim.shots import pairs_of, shots_file

if TYPE_CHECKING:
    from atomloss.decoders.envelope_mle import PreparedEnvelopeMLE
    from atomloss.decoders.gurobi import MilpSolution, ParityMilp

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "belief_matching"
LABELS = {
    "ip": "ebp_or_rt_av1",
    "z1": "ebp_z1_rt_av1",
    "uf": "ebp_rt_av1_uf",
    "milp": "envelope_mle",
}
LIMITS = (Status.TIMEOUT_INCUMBENT, Status.TIMEOUT_NO_INCUMBENT, Status.HARD_TIMEOUT)
RETRY_SECONDS = (300, 1200, 10_800)


def read_loop(
    directory: Path,
    cfg: Config,
    point: PointResult,
    label: str,
    loop: int,
    sizes: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read both replicas of one decoder in loss-pattern order."""
    obs_index = int(cfg.meta.tags["circuit"] == "transversal")
    obs, pred, status = [], [], []
    for b, n in enumerate(sizes):
        path = shots_file(directory, point.d, point.p_index, loop, b)
        with np.load(path, allow_pickle=False) as z:
            first = b * cfg.sampling.block_patterns
            if (
                int(z["m"]) != 2
                or int(z["n_patterns"]) != n
                or int(z["obs_index_" + label]) != obs_index
                or not np.array_equal(z["pattern"], np.tile(np.arange(first, first + n), 2))
            ):
                raise ValueError(f"unexpected shot layout in {path}")
            for bits, key in [(obs, z["obs"][obs_index]), (pred, z["pred_" + label])]:
                if key.shape != ((2 * n + 7) // 8,):
                    raise ValueError(f"invalid packed bits in {path}")
                bits.append(np.unpackbits(key, bitorder="little", count=2 * n).reshape(2, n).T)
            status.append(z["status_" + label].reshape(2, n).T)
    return np.concatenate(obs), np.concatenate(pred), np.concatenate(status)


@dataclass
class Run:
    cfg: Config
    point: Point
    result: PointResult
    directory: Path
    sizes: tuple[int, ...]

    @classmethod
    def read(cls, path: Path, distance: int) -> Run:
        result = load_result(path)
        cfg = config_from_dict(result.config)
        tags = cfg.meta.tags
        if result.rng_layout != RNG_LAYOUT or result.config_hash != config_hash(cfg):
            raise ValueError("RNG layout or config hash mismatch")
        if tags.get("campaign") != "belief_matching" or tags["study"] not in {
            "fixed",
            "milp",
            "higher",
            "higher_large",
            "unflagged",
        }:
            raise ValueError("expected a Belief-Matching operating-point result")
        # A small --max-shots smoke run is allowed. All physics, seeds, decoder
        # parameters and block sizes must match the distributed config.
        reference = (
            CONFIGS / str(tags["study"]) / str(tags["circuit"]) / f"{tags['composition']}.toml"
        )
        if not reference.resolve().is_relative_to(CONFIGS):
            raise ValueError("invalid campaign tags")
        expected = load_config(reference)
        if (
            cfg.stopping.max_shots > expected.stopping.max_shots
            or cfg.meta.tags != expected.meta.tags
            or replace(
                cfg,
                runtime=expected.runtime,
                stopping=replace(cfg.stopping, max_shots=expected.stopping.max_shots),
            )
            != expected
        ):
            raise ValueError("run does not match the campaign configuration")
        pt = next((p for p in cfg.points() if p.d == distance), None)
        data = next((p for p in result.points if p.d == distance), None)
        if not pt or not data or data.p_index != pt.p_index:
            raise ValueError(f"missing d={distance} from {path}")
        plan = LoopSchedule(cfg.stopping, 2, cfg.sampling.block_patterns).plan(0)
        if not plan or data.p != pt.p or data.status != "done" or data.loop_shots != [plan.shots]:
            raise ValueError(f"expected a complete single loop at d={distance}")
        return cls(cfg, pt, data, shots_dir(path), plan.block_sizes())

    def read_bits(self, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if label not in self.result.decoders or label not in self.cfg.decoders:
            raise ValueError(f"result lacks decoder {label}. Check --comparator and --other")
        truth, dec, codes = read_loop(self.directory, self.cfg, self.result, label, 0, self.sizes)
        stats = self.result.decoders[label]
        per_pattern = (truth != dec).sum(axis=1)
        if (
            truth.size != stats.shots
            or per_pattern.sum() != stats.errors
            or per_pattern @ per_pattern != stats.sum_sq
            or np.count_nonzero(codes == Status.HARD_TIMEOUT) != stats.hard_timeouts
            or np.count_nonzero(codes) != stats.solver_timeouts + stats.hard_timeouts
            or stats.unmatched
            or stats.flag_no_candidate
            or not np.isin(codes, [Status.OK, *LIMITS]).all()
        ):
            raise ValueError(f"inconsistent shot data or unexpected decoder status for {label}")
        return truth, dec, codes

    def check_pairs(self, truth: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
        """Verify discordances and cross moments on the original, pre-retry shots."""
        labels = [k for k in self.cfg.decoders if k in predictions]
        failed = {k: (predictions[k] != truth).T.ravel() for k in labels}
        for left, right in pairs_of(labels):
            stats = PairStats()
            stats.add_chunk(failed[left], failed[right], 2)
            name = pair_key(left, right)
            if stats != self.result.paired.get(name):
                raise ValueError(f"inconsistent paired statistics for {name}")


# The parent constructs the model once. Each worker opens its own solver environment.
_prepared: PreparedEnvelopeMLE
_inputs: list[ShotInputs]


def _init_worker(prepared: PreparedEnvelopeMLE, inputs: list[ShotInputs]) -> None:
    from atomloss.decoders.gurobi import close_env

    global _prepared, _inputs
    _prepared = prepared
    _inputs = inputs
    Finalize(None, close_env, exitpriority=10)


def check_witness(milp: ParityMilp, sol: MilpSolution) -> None:
    """Verify the rounded solution independently of the solver's status and bound."""
    if sol.x is None or sol.y is None or sol.prediction is None:
        raise RuntimeError("missing MILP incumbent")
    x = sol.x.astype(np.int64)
    y = sol.y.astype(np.int64)
    syndrome = np.asarray(milp.a_x @ x).ravel()
    flips = int(milp.o_x @ x)
    objective = float(milp.c @ x)
    if milp.a_y is not None:
        if milp.group_ptr is None or milp.o_y is None or milp.w is None:
            raise RuntimeError("incomplete loss model")
        if not np.all(np.add.reduceat(y, milp.group_ptr[:-1]) == 1):
            raise RuntimeError("loss candidates violate the one-hot constraints")
        syndrome += np.asarray(milp.a_y @ y).ravel()
        flips += int(milp.o_y @ y)
        objective += float(milp.w @ y)
    if not np.array_equal(syndrome & 1, milp.syndrome):
        raise RuntimeError("MILP parity mismatch")
    if bool(flips & 1) != sol.prediction:
        raise RuntimeError("MILP logical observable mismatch")
    if not abs(objective - sol.objective) < 1e-7:
        raise RuntimeError("MILP objective mismatch")


def _solve(index: tuple[int, int]) -> bool:
    from atomloss.decoders.gurobi import solve_parity_milp

    b, k = index
    # Open lazily so a solver startup error propagates to the parent through imap.
    session = _prepared.open()
    milp = session.build(_inputs[b], k)
    for limit in RETRY_SECONDS:
        params = replace(session.params, time_limit=limit, hard_timeout=limit + 60)
        sol = solve_parity_milp(milp, params, env=session.env)
        if sol.status in LIMITS:
            continue
        gap = sol.objective - sol.bound
        if (
            sol.status != Status.OK
            or sol.use_fallback
            or sol.gurobi_status != 2
            or not math.isfinite(gap)
            or not -2e-5 <= gap <= params.mip_gap * abs(sol.objective) + 2e-5
        ):
            raise RuntimeError("uncertified retry")
        check_witness(milp, sol)
        return bool(sol.prediction)
    raise RuntimeError("a retry exhausted all time limits. No aggregate was written")


def retry(run: Run, truth: np.ndarray, pred: np.ndarray, codes: np.ndarray, workers: int) -> None:
    from atomloss.decoders.envelope_mle import prepare

    cfg, pt = run.cfg, run.point
    dc = cfg.decoders["envelope_mle"]
    if not isinstance(dc, EnvelopeMLEConfig) or dc.mip_gap != 0.001:
        raise ValueError("expected the 0.1% Envelope-MLE configuration")
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    if bundle.sha256 != run.result.circuit["sha256"]:
        raise ValueError("circuit hash mismatch")
    model = prepare(LossProblem.build(bundle, dc.detectors, dc.observable), dc)
    sampler = LossSampler(bundle.circuit, pt.noise.herald_flip)
    inputs = []
    targets = []
    jobs = []
    for b, n in enumerate(run.sizes):
        start = b * cfg.sampling.block_patterns
        stop = start + n
        selection = np.flatnonzero(codes[start:stop].T.ravel())
        if not len(selection):
            continue
        seed = block_seed(cfg.sampling.seed, pt.d, pt.p, 0, b)
        batch = sampler.sample(n, 2, seed)
        obs = batch.obs_bool()[:, model.view.obs_index].reshape(2, n).T
        if not np.array_equal(obs, truth[start:stop]):
            raise ValueError("regenerated observables differ from saved shots")
        chosen = shot_inputs(model.view, batch, selection)
        if chosen.trivial.any() or chosen.no_candidate.any():
            raise ValueError("unexpected trivial or missing-candidate retry")
        for k, index in enumerate(selection):
            jobs.append((len(inputs), k))
            targets.append((start + index % n, index // n))
        inputs.append(chosen)
    # A caller may already have a Gurobi environment and its background threads.
    # Spawn clean interpreters so workers never inherit solver locks.
    with get_context("spawn").Pool(min(workers, len(jobs)), _init_worker, (model, inputs)) as pool:
        for key, bit in zip(targets, pool.imap(_solve, jobs), strict=True):
            pred[key] = bit
        # Give the worker finalizers a chance to release the solver environments.
        pool.close()
        pool.join()
    print(f"Resolved {len(jobs)} timeouts at the original {dc.mip_gap:.1%} gap.", file=sys.stderr)


def replay(run: Run, other: Run, comparator: str, workers: int) -> dict[str, str | float | int]:
    if (
        run.cfg.meta.tags["study"] not in {"fixed", "higher", "higher_large"}
        or run.point != other.point
        or run.sizes != other.sizes
        or run.cfg.sampling != other.cfg.sampling
        or run.cfg.meta.tags["circuit"] != other.cfg.meta.tags["circuit"]
        or run.cfg.meta.tags["loss_share"] != other.cfg.meta.tags["loss_share"]
        or run.result.circuit["sha256"] != other.result.circuit["sha256"]
    ):
        raise ValueError("cannot pair results with different circuits or sampling layouts")
    truth, a, sa = run.read_bits("ebp_rt_av1")
    obs_b, b, sb = other.read_bits(LABELS[comparator])
    obs_c, c, sc = run.read_bits("em_pub")
    if sa.any() or sc.any() or not np.array_equal(truth, obs_b) or not np.array_equal(truth, obs_c):
        raise ValueError("reference status or observable mismatch")
    run.check_pairs(truth, {"ebp_rt_av1": a, LABELS[comparator]: b, "em_pub": c})
    if sb.any():
        if comparator != "milp" or workers < 1:
            raise ValueError("unresolved shots. Use --retry for MILP timeouts")
        retry(other, truth, b, sb, workers)
    counts = np.stack([np.sum(x != truth, axis=1) for x in (a, b, c)])
    hist = np.bincount(np.array([9, 3, 1]) @ counts, minlength=27)
    tags = run.cfg.meta.tags
    return {
        "study": "fixed" if tags["study"] == "fixed" else "higher",
        "circuit": str(tags["circuit"]),
        "d": run.point.d,
        "eta": float(tags["loss_share"]),
        "p": run.point.p,
        "shots": truth.size,
        "comparator": comparator,
        "bmpe_errors": int(counts[0].sum()),
        "comparator_errors": int(counts[1].sum()),
        "em_errors": int(counts[2].sum()),
        **dict(zip(BINS, hist.tolist(), strict=True)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--comparator", choices=LABELS, required=True)
    p.add_argument("--other", type=Path, help="separate MILP or unflagged-loss result")
    p.add_argument(
        "--retry",
        action="store_true",
        help=f"retry solver timeouts with successive limits in seconds {RETRY_SECONDS}",
    )
    p.add_argument("--workers", type=int, default=1, help="parallel solver workers")
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    try:
        run = Run.read(args.result, args.d)
        other = Run.read(args.other, args.d) if args.other else run
        row = replay(run, other, args.comparator, args.workers if args.retry else 0)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        p.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
