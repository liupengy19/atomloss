"""EnvelopeInstance: the static decoding data of Envelope-BP for one problem, as flat arrays.

An instance holds three tables over the detectors of one ``LossProblem``:

- **mechanisms**: the error mechanisms of the loss-free noisy circuit (detector sets, CSR, with an
  observable bit and a probability), one per distinct (detectors, observable);
- **envelope rows**: the distinct (detectors, observable) rows of the envelopes of all reachable
  loss events (``EventRows``; every row is a fair coin, p = 1/2);
- **classes**: per measurement ``m`` the candidate loss classes. The candidate events of ``m``
  (``measurement_to_loss[m]``, ascending, i.e. in order along the atom's path: only shuttling
  swaps move an atom and the events of one measurement all lie on one life of it) that produce the
  same set of rows form one class. A second loss of a lost atom changes nothing, so the class of a
  loss pattern is that of the *first* lost candidate event, and

      P(first loss at event k) = p_k * prod_{j before k} (1 - p_j),
      class_prob[c] = sum_{k in c} P(first loss at k),   meas_noloss[m] = prod_k (1 - p_k).

Conditioned on the class of every heralded measurement, each row of the chosen class is an
independent fair coin and every other row is absent: that is what the decoders exploit.

**Priors given the heralds.** A herald is wrong with probability ``r = herald_flip`` (the
sampler XORs every herald with Bernoulli(r)). For a heralded measurement

    pi_c ∝ (1 - r) class_prob[c],   pi_null ∝ r meas_noloss[m]   (pi_null = 0 without null_class),

and for a measurement whose herald is down (``unflagged_factors``)

    pi_c ∝ r class_prob[c],   pi_null ∝ (1 - r) meas_noloss[m].

``event_meas`` / ``event_class`` map every loss event to its measurement and class (-1 for an
event no measurement sees), which the oracle mode uses to turn a true loss pattern into classes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from atomloss.loss.model import LossModel

__all__ = ["EnvelopeInstance", "RowTable", "csr_lists", "group_classes"]

Key = tuple[tuple[int, ...], bool]


def csr_lists(ptr: np.ndarray, ind: np.ndarray) -> list[tuple[int, ...]]:
    """Rows of a CSR table as tuples."""
    p, x = ptr.tolist(), ind.tolist()
    return [tuple(x[p[i] : p[i + 1]]) for i in range(len(p) - 1)]


def _csr(rows: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """(int32 indptr, int32 indices) of a list of rows."""
    ptr = np.zeros(len(rows) + 1, dtype=np.int32)
    ptr[1:] = np.cumsum(np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows)))
    flat = [v for r in rows for v in r]
    return ptr, np.asarray(flat, dtype=np.int32)


@dataclass(frozen=True, slots=True, eq=False)
class RowTable:
    """Distinct (detectors, observable) keys in first-appearance order (envelope rows)."""

    keys: list[Key]
    index: dict[Key, int]

    @classmethod
    def empty(cls) -> RowTable:
        return cls([], {})

    def add(self, key: Key) -> int:
        """Id of ``key``, appended when new."""
        i = self.index.get(key)
        if i is None:
            i = self.index[key] = len(self.keys)
            self.keys.append(key)
        return i


@dataclass(frozen=True, slots=True, eq=False)
class EnvelopeInstance:
    """Mechanisms, envelope rows and loss classes of one problem (see the module docstring)."""

    num_detectors: int
    pauli_ptr: np.ndarray  # int32 [P + 1]: detectors of mechanism j (ascending)
    pauli_det: np.ndarray  # int32
    pauli_obs: np.ndarray  # uint8 [P]: mechanism flips the observable
    pauli_p: np.ndarray  # float64 [P]: probability (independent rule over equal mechanisms)
    env_ptr: np.ndarray  # int32 [G + 1]: detectors of envelope row g (ascending)
    env_det: np.ndarray  # int32
    env_obs: np.ndarray  # uint8 [G]
    meas_class_ptr: np.ndarray  # int32 [M + 1]: classes of measurement m
    class_prob: np.ndarray  # float64 [C]: P(first loss in class c), no herald information
    class_row_ptr: np.ndarray  # int32 [C + 1]: rows of class c (ascending)
    class_rows: np.ndarray  # int32
    meas_noloss: np.ndarray  # float64 [M]: P(no candidate event of m occurs)
    meas_row_ptr: np.ndarray  # int32 [M + 1]: union of the rows of m's classes (ascending)
    meas_rows: np.ndarray  # int32
    event_meas: np.ndarray  # int32 [L]: measurement of every loss event (-1: none)
    event_class: np.ndarray  # int32 [L]: class of every loss event (-1: none)
    herald_flip: float  # r: probability that a herald is wrong

    @property
    def num_pauli(self) -> int:
        return len(self.pauli_ptr) - 1

    @property
    def num_env(self) -> int:
        return len(self.env_ptr) - 1

    @property
    def num_measurements(self) -> int:
        return len(self.meas_class_ptr) - 1

    @property
    def num_classes(self) -> int:
        return len(self.class_prob)

    def pauli_keys(self) -> list[Key]:
        obs = self.pauli_obs.astype(bool).tolist()
        return [(d, obs[j]) for j, d in enumerate(csr_lists(self.pauli_ptr, self.pauli_det))]

    def env_keys(self) -> list[Key]:
        obs = self.env_obs.astype(bool).tolist()
        return [(d, obs[g]) for g, d in enumerate(csr_lists(self.env_ptr, self.env_det))]

    def class_rows_of(self, c: int) -> np.ndarray:
        return self.class_rows[self.class_row_ptr[c] : self.class_row_ptr[c + 1]]

    def class_sizes(self) -> np.ndarray:
        """int64 [C] rows per class."""
        return np.diff(self.class_row_ptr).astype(np.int64)

    def class_measurement(self) -> np.ndarray:
        """int64 [C] measurement of every class."""
        return np.repeat(np.arange(self.num_measurements), np.diff(self.meas_class_ptr))

    def subset_counts(self) -> np.ndarray:
        """float64 [M]: sum over the classes of m of 2**rows (row subsets to enumerate)."""
        sizes = np.exp2(self.class_sizes().astype(np.float64))
        return np.bincount(self.class_measurement(), weights=sizes, minlength=self.num_measurements)

    def _log_normalized(self, lost: np.ndarray, null: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(log lost / total per class, log null / total per measurement), total per measurement
        (a measurement whose total is 0 keeps only the null class)."""
        meas = self.class_measurement()
        total = np.bincount(meas, weights=lost, minlength=self.num_measurements) + null
        empty = total <= 0.0
        null = np.where(empty, 1.0, null)
        total = np.where(empty, 1.0, total)
        with np.errstate(divide="ignore"):
            return np.log(lost / total[meas]), np.log(null / total)

    def class_log_priors(self, *, null_class: bool) -> tuple[np.ndarray, np.ndarray]:
        """(float64 [C], float64 [M]) normalized log priors of the classes and of the null class
        of a heralded measurement (-inf: impossible)."""
        r = self.herald_flip
        lost = self.class_prob * (1.0 - r)
        null = self.meas_noloss * r if null_class else np.zeros(self.num_measurements)
        return self._log_normalized(lost, null)

    def class_log_priors_unflagged(self) -> tuple[np.ndarray, np.ndarray]:
        """The same for a measurement whose herald is down."""
        r = self.herald_flip
        return self._log_normalized(self.class_prob * r, self.meas_noloss * (1.0 - r))

    def row_marginals(self, cls_lp: np.ndarray) -> np.ndarray:
        """float64 aligned with ``meas_rows``: ``q_g = 1/2 sum_{c of m containing g} P(c)``, the
        prior flip probability of every row of every measurement (classes with ``cls_lp``)."""
        out = np.zeros(len(self.meas_rows), dtype=np.float64)
        prob = np.exp(cls_lp)
        ptr = self.meas_row_ptr
        for m in range(self.num_measurements):
            lo, hi = int(ptr[m]), int(ptr[m + 1])
            if lo == hi:
                continue
            local = {int(g): i for i, g in enumerate(self.meas_rows[lo:hi].tolist())}
            for c in range(int(self.meas_class_ptr[m]), int(self.meas_class_ptr[m + 1])):
                for g in self.class_rows_of(c).tolist():
                    out[lo + local[g]] += 0.5 * prob[c]
        return out


def group_classes(model: LossModel, event_rows: Sequence[tuple[int, ...]]) -> dict[str, np.ndarray]:
    """Class tables of every measurement from the (ascending) row ids of every loss event.

    ``event_rows[e]`` is the sorted tuple of the global row ids of event ``e`` (unreachable
    events are never read). Classes keep their first appearance along the atom's path.
    """
    probs = model.loss_prob.tolist()
    m2l = model.measurement_to_loss
    ptr, ind = m2l.indptr.tolist(), m2l.indices.tolist()
    event_meas = np.full(model.num_loss, -1, dtype=np.int32)
    event_class = np.full(model.num_loss, -1, dtype=np.int32)
    class_prob: list[float] = []
    class_rows: list[tuple[int, ...]] = []
    meas_class_ptr = [0]
    meas_noloss: list[float] = []
    meas_rows: list[list[int]] = []
    for m in range(model.num_measurements):
        survive = 1.0
        ids: dict[tuple[int, ...], int] = {}
        for e in ind[ptr[m] : ptr[m + 1]]:  # ascending: along the atom's path
            rows = event_rows[e]
            c = ids.get(rows)
            if c is None:
                c = ids[rows] = len(class_prob)
                class_prob.append(0.0)
                class_rows.append(rows)
            class_prob[c] += probs[e] * survive
            survive *= 1.0 - probs[e]
            event_meas[e] = m
            event_class[e] = c
        meas_class_ptr.append(len(class_prob))
        meas_noloss.append(survive)
        meas_rows.append(sorted({g for rows in ids for g in rows}))
    class_row_ptr, class_rows_flat = _csr(class_rows)
    meas_row_ptr, meas_rows_flat = _csr(meas_rows)
    return {
        "meas_class_ptr": np.asarray(meas_class_ptr, dtype=np.int32),
        "class_prob": np.asarray(class_prob, dtype=np.float64),
        "class_row_ptr": class_row_ptr,
        "class_rows": class_rows_flat,
        "meas_noloss": np.asarray(meas_noloss, dtype=np.float64),
        "meas_row_ptr": meas_row_ptr,
        "meas_rows": meas_rows_flat,
        "event_meas": event_meas,
        "event_class": event_class,
    }


def build_instance(
    num_detectors: int,
    pauli: Sequence[tuple[Key, float]],
    rows: RowTable,
    event_rows: Sequence[tuple[int, ...]],
    model: LossModel,
    herald_flip: float,
) -> EnvelopeInstance:
    """An instance from its mechanisms ((key, p) in order), its row table and the row ids of
    every loss event."""
    pauli_ptr, pauli_det = _csr([k[0] for k, _ in pauli])
    env_ptr, env_det = _csr([k[0] for k in rows.keys])
    return EnvelopeInstance(
        num_detectors=num_detectors,
        pauli_ptr=pauli_ptr,
        pauli_det=pauli_det,
        pauli_obs=np.asarray([k[1] for k, _ in pauli], dtype=np.uint8),
        pauli_p=np.asarray([p for _, p in pauli], dtype=np.float64),
        env_ptr=env_ptr,
        env_det=env_det,
        env_obs=np.asarray([k[1] for k in rows.keys], dtype=np.uint8),
        herald_flip=float(herald_flip),
        **group_classes(model, event_rows),
    )
