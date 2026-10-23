"""Reference loss sampler: regenerate the circuit of every pattern and sample it with stim.

One circuit per loss pattern: slow but obviously correct, so it serves as the oracle for tests.
Per distinct pattern it builds ``circuit_from_loss_events`` and samples its shots with
``compile_detector_sampler``. Heralds are the measurements that each lost atom reaches first,
XOR independent Bernoulli(``herald_flip``) flips per shot and measurement. Output layout and seeding
contract match ``LossSampler.sample`` (not its bits).
"""

from __future__ import annotations

import numpy as np
import stim

from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import LossModel
from atomloss.loss.regen import circuit_from_loss_events


class ReferenceSampler:
    """Same constructor and ``sample`` signature as ``LossSampler``."""

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        if not 0.0 <= herald_flip <= 1.0:
            raise ValueError(f"herald_flip must lie in [0, 1], got {herald_flip}")
        self.herald_flip = float(herald_flip)
        self.pauli_free = pauli_free
        self.model = LossModel.from_circuit(circuit)
        source = self.model.pauli_free_circuit if pauli_free else self.model.circuit
        self._regen = LossModel.from_circuit(source) if pauli_free else self.model
        self.num_loss = self.model.num_loss
        self.num_measurements = self.model.num_measurements
        self.num_detectors = circuit.num_detectors
        self.num_observables = circuit.num_observables

    def sample(
        self,
        n_patterns: int,
        m: int,
        seed: int,
        *,
        forced: np.ndarray | None = None,
        return_patterns: bool = False,
    ) -> ShotBatch:
        if n_patterns < 1 or m < 1:
            raise ValueError(f"need n_patterns >= 1 and m >= 1, got {n_patterns} and {m}")
        pattern_ss, shot_ss, herald_ss = np.random.SeedSequence(seed).spawn(3)
        if forced is None:
            rng = np.random.default_rng(pattern_ss)
            patterns = rng.random((n_patterns, self.num_loss)) < self.model.loss_prob
        else:
            patterns = np.asarray(forced, dtype=np.bool_)
            if patterns.shape != (n_patterns, self.num_loss):
                raise ValueError(
                    f"forced must have shape {(n_patterns, self.num_loss)}, got {patterns.shape}"
                )
        shots = n_patterns * m
        det = np.zeros((shots, self.num_detectors), dtype=np.bool_)
        obs = np.zeros((shots, self.num_observables), dtype=np.bool_)
        herald = np.zeros((shots, self.num_measurements), dtype=np.bool_)
        # Shots of pattern i are rows i, i + n, ..., i + (m - 1) n (replica-major).
        unique, inverse = np.unique(patterns, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        stim_seeds = shot_ss.generate_state(len(unique), np.uint64)
        for u, row in enumerate(unique):
            members = np.flatnonzero(inverse == u)
            rows = (members[None, :] + n_patterns * np.arange(m)[:, None]).ravel()
            events = np.flatnonzero(row)
            circuit = circuit_from_loss_events(self._regen, events)
            sampler = circuit.compile_detector_sampler(seed=int(stim_seeds[u]))
            d, o = sampler.sample(len(rows), separate_observables=True)
            det[rows], obs[rows] = d, o
            lost = self.model.loss_to_measurement.take(events)
            herald[np.ix_(rows, lost)] = True
        if self.herald_flip > 0:
            rng = np.random.default_rng(herald_ss)
            herald ^= rng.random(herald.shape) < self.herald_flip
        return ShotBatch(
            det=_pack(det),
            obs=_pack(obs),
            herald=_pack(herald),
            n_patterns=n_patterns,
            m=m,
            loss_patterns=_pack(patterns) if return_patterns else None,
        )


def _pack(bits: np.ndarray) -> np.ndarray:
    """bool [S, rows] -> uint8 [rows, ceil(S / 8)] packed along shots (little-endian)."""
    return np.packbits(bits.T, axis=1, bitorder="little")
