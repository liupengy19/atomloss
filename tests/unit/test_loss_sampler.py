"""LossSampler: exact unit behaviour, loss state machine against the CSR maps, layout, contract."""

from __future__ import annotations

import gzip
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import stim

from atomloss.loss import LossModel, LossSampler, ReferenceSampler, ShotBatch
from atomloss.loss.sampler import _Gate2, _Run

GOLDEN = Path(__file__).parents[1] / "fixtures" / "golden"
SHOTS = 4096


def golden_names() -> list[str]:
    path = GOLDEN / "circuits" / "index.json"
    return [e["name"] for e in json.loads(path.read_text())] if path.is_file() else []


def golden(name: str) -> stim.Circuit:
    """Fixture circuit as stored (arguments rounded to 6 digits; fine for sampling)."""
    path = GOLDEN / "circuits" / f"{name}.stim.gz"
    if not path.is_file():
        pytest.skip("golden fixtures missing; run tools/make_fixtures.py")
    return stim.Circuit(gzip.decompress(path.read_bytes()).decode())


def bits(rows: np.ndarray, count: int) -> np.ndarray:
    """uint8 [rows, ceil(count/8)] -> bool [count, rows]."""
    return np.unpackbits(rows, axis=1, count=count, bitorder="little").T.astype(np.bool_)


def alternating(n: int, num_loss: int) -> np.ndarray:
    """Patterns where every loss event is lost in odd patterns only."""
    return np.repeat((np.arange(n) % 2 == 1)[:, None], num_loss, axis=1)


def sample(text: str, forced: np.ndarray | None = None, pauli_free: bool = False) -> ShotBatch:
    sampler = LossSampler(stim.Circuit(text), 0.0, pauli_free=pauli_free)
    n = SHOTS if forced is None else len(forced)
    return sampler.sample(n, 1, 7, forced=forced, return_patterns=True)


def lost_events(batch: ShotBatch) -> np.ndarray:
    assert batch.loss_patterns is not None
    return bits(batch.loss_patterns, batch.n_patterns)


def assert_half(x: np.ndarray) -> None:
    z = (x.mean() - 0.5) / np.sqrt(0.25 / len(x))
    assert abs(z) < 5, z


# --------------------------------------------------------------------------------------------
# Tiny deterministic circuits
# --------------------------------------------------------------------------------------------


def test_lost_control_drops_cx() -> None:
    text = """
        R 0 1
        X_ERROR(1) 0
        I_ERROR[loss](0.5) 0
        CX 0 1
        M 0 1
        DETECTOR rec[-1]
        DETECTOR rec[-2]
    """
    batch = sample(text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det, herald = batch.det_bool(), batch.herald_bool()
    np.testing.assert_array_equal(det[:, 0], ~lost)  # target flipped only if the CX ran
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])  # lost control: random outcome
    np.testing.assert_array_equal(herald, np.stack([lost, np.zeros_like(lost)], axis=1))


def test_lost_target_gives_no_z_kickback() -> None:
    # Target prepared in |+>, so a Z on it is not a stabilizer; CX kicks it back to the control.
    text = """
        RX 0 1
        Z_ERROR(1) 1
        I_ERROR[loss](0.5) 1
        CX 0 1
        MX 0
        DETECTOR rec[-1]
    """
    batch = sample(text, alternating(SHOTS, 1))
    np.testing.assert_array_equal(batch.det_bool()[:, 0], ~lost_events(batch)[:, 0])


def test_shuttle_swap_moves_loss() -> None:
    text = """
        R 0 1 2
        I_ERROR[loss](0.5) 0
        SWAP[SHUTTLING_SWAP] 0 1
        X_ERROR(1) 2
        CX 2 0 2 1
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
    """
    batch = sample(text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det, herald = batch.det_bool(), batch.herald_bool()
    np.testing.assert_array_equal(det[:, 0], True)  # qubit 0 now holds the unlost atom
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])
    np.testing.assert_array_equal(herald[:, 1], lost)
    assert not herald[:, [0, 2]].any()


def test_refill_clears_loss() -> None:
    text = """
        R 0 1
        I_ERROR[loss](0.5) 0
        R[REFILL] 0
        X_ERROR(1) 1
        CX 1 0
        M 0
        DETECTOR rec[-1]
    """
    batch = sample(text, alternating(64, 1))
    assert batch.det_bool().all() and not batch.herald_bool().any()


def test_measurement_refills_implicitly() -> None:
    text = """
        R 0 1
        I_ERROR[loss](0.5) 0
        M 0
        X_ERROR(1) 1
        CX 1 0
        M 0
        DETECTOR rec[-1] rec[-2]
    """
    batch = sample(text, alternating(64, 1))
    lost = lost_events(batch)[:, 0]
    assert batch.det_bool().all()  # the second CX always runs
    np.testing.assert_array_equal(batch.herald_bool(), np.stack([lost, np.zeros_like(lost)], 1))


def test_lost_physical_swap_is_dropped() -> None:
    text = """
        R 0 1
        X_ERROR(1) 0
        I_ERROR[loss](0.5) 1
        SWAP 0 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """
    batch = sample(text, alternating(SHOTS, 1))
    lost = lost_events(batch)[:, 0]
    det = batch.det_bool()
    np.testing.assert_array_equal(det[:, 0], lost)  # the |1> stays on qubit 0 if dropped
    np.testing.assert_array_equal(det[~lost, 1], True)
    assert_half(det[lost, 1])
    np.testing.assert_array_equal(batch.herald_bool()[:, 1], lost)


@pytest.mark.parametrize("pauli_free", [False, True])
def test_lost_measurements_are_random_in_both_bases(pauli_free: bool) -> None:
    text = """
        R 0
        RX 1
        I_ERROR[loss](1) 0 1
        M 0
        MX 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
    """
    batch = sample(text, pauli_free=pauli_free)
    det = batch.det_bool()
    assert_half(det[:, 0])
    assert_half(det[:, 1])
    assert batch.herald_bool().all()


def test_pauli_free_removes_noise_only() -> None:
    text = "R 0 1\nX_ERROR(1) 0\nM(1) 1\nM 0\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
    assert sample(text).det_bool().all()
    assert not sample(text, pauli_free=True).det_bool().any()


# --------------------------------------------------------------------------------------------
# Loss state machine against the LossModel maps (exact)
# --------------------------------------------------------------------------------------------


class TracingSampler(LossSampler):
    """Records the dropped-gate mask of every two-qubit gate step."""

    def __init__(self, circuit: stim.Circuit, herald_flip: float) -> None:
        super().__init__(circuit, herald_flip)
        self.trace: list[tuple[int, np.ndarray]] = []

    def _dropped(self, run: _Run, step: _Gate2) -> np.ndarray:
        dropped = super()._dropped(run, step)
        self.trace.append((step.first, dropped.copy()))
        return dropped


def csr_matrix(table, num_cols: int) -> sp.csr_matrix:
    data = np.ones(table.nnz, dtype=np.int32)
    return sp.csr_matrix((data, table.indices, table.indptr), shape=(table.num_rows, num_cols))


def check_state_machine(
    circuit: stim.Circuit,
    patterns: np.ndarray | None,
    n: int,
    model: LossModel | None = None,
    sampler: TracingSampler | None = None,
) -> None:
    """Dropped gates and heralds (r = 0) must equal gate_to_loss / measurement_to_loss @ P."""
    model = model or LossModel.from_circuit(circuit)
    sampler = sampler or TracingSampler(circuit, 0.0)
    sampler.trace.clear()
    assert (sampler.num_loss, sampler.num_gates) == (model.num_loss, model.num_gates)
    batch = sampler.sample(n, 1, 11, forced=patterns, return_patterns=True)
    assert batch.loss_patterns is not None
    pat = bits(batch.loss_patterns, n)
    if patterns is not None:
        np.testing.assert_array_equal(pat, patterns)
    p_t = pat.T.astype(np.int32)
    want_drop = (csr_matrix(model.gate_to_loss, model.num_loss) @ p_t) > 0
    got_drop = np.zeros_like(want_drop)
    for first, dropped in sampler.trace:
        got_drop[first : first + len(dropped)] = bits(dropped, n).T
    np.testing.assert_array_equal(got_drop, want_drop)
    want_lost = (csr_matrix(model.measurement_to_loss, model.num_loss) @ p_t) > 0
    np.testing.assert_array_equal(bits(batch.herald, n).T, want_lost)


@pytest.mark.parametrize("name", golden_names())
def test_state_machine_matches_maps(name: str) -> None:
    circuit = golden(name)
    model = LossModel.from_circuit(circuit)
    sampler = TracingSampler(circuit, 0.0)
    rng = np.random.default_rng(5)
    dense = rng.random((200, model.num_loss)) < np.minimum(10 * model.loss_prob, 0.5)
    check_state_machine(circuit, dense, 200, model, sampler)
    check_state_machine(circuit, None, 64, model, sampler)  # the sampler's own Bernoulli draws


def test_heralds_exact_at_d7() -> None:
    circuit = golden("midswap_mem_alt_d7_prod")
    check_state_machine(circuit, None, 64)


class EagerMigration(TracingSampler):
    """Replaces the simulator before nearly every step (smallest record budget)."""

    record_bytes = 0
    min_record_rows = 0

    def __init__(self, circuit: stim.Circuit, herald_flip: float) -> None:
        super().__init__(circuit, herald_flip)
        self.migrations = 0

    def _migrate(self, run: _Run) -> None:
        self.migrations += 1
        super()._migrate(run)


@pytest.mark.parametrize(
    "name", ["midswap_mem_alt_d3_mix", "toric_midswap_mem_alt_d4_mix", "rotated_tele_fixed_d3_mix"]
)
def test_state_machine_survives_simulator_migration(name: str) -> None:
    circuit = golden(name)
    model = LossModel.from_circuit(circuit)
    sampler = EagerMigration(circuit, 0.0)
    rng = np.random.default_rng(8)
    dense = rng.random((40, model.num_loss)) < np.minimum(10 * model.loss_prob, 0.5)
    check_state_machine(circuit, dense, 40, model, sampler)
    assert sampler.migrations > 10


def test_record_budget_triggers_migration_at_production_batch_sizes() -> None:
    sampler = LossSampler(golden("midswap_mem_alt_d5_mix"), 0.0)
    assert not any(sampler._checkpoints(64))  # small batches keep one simulator
    width = 10_000 * 2 // 8
    assert sum(sampler._checkpoints(width)) >= 2
    batch = sampler.sample(10_000, 2, 5)
    np.testing.assert_array_equal(batch.det, sampler.sample(10_000, 2, 5).det)


# --------------------------------------------------------------------------------------------
# Layout, determinism, contract
# --------------------------------------------------------------------------------------------


def test_determinism() -> None:
    sampler = LossSampler(golden("midswap_mem_alt_d3_mix"), 0.01)
    a = sampler.sample(64, 2, 123, return_patterns=True)
    b = sampler.sample(64, 2, 123, return_patterns=True)
    c = sampler.sample(64, 2, 124, return_patterns=True)
    for field in ("det", "obs", "herald", "loss_patterns"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert not np.array_equal(a.det, c.det) and not np.array_equal(a.herald, c.herald)
    again = LossSampler(golden("midswap_mem_alt_d3_mix"), 0.01).sample(64, 2, 123)
    np.testing.assert_array_equal(again.det, a.det)
    np.testing.assert_array_equal(again.herald, a.herald)


def _sample_digest(seed: int) -> bytes:
    batch = LossSampler(golden("midswap_mem_alt_d3_prod"), 0.01).sample(40, 2, seed)
    return batch.det.tobytes() + batch.obs.tobytes() + batch.herald.tobytes()


def test_same_bytes_in_other_processes() -> None:
    seeds = [1, 2, 2**64 - 1]
    with multiprocessing.get_context("fork").Pool(2) as pool:
        remote = pool.map(_sample_digest, seeds)
    assert remote == [_sample_digest(s) for s in seeds]
    assert remote[0] != remote[1]


@pytest.mark.parametrize(("n", "m"), [(16, 4), (13, 3), (13, 1), (1, 5)])
def test_replicas_share_loss(n: int, m: int) -> None:
    circuit = golden("midswap_mem_alt_d3_pure_loss")
    model = LossModel.from_circuit(circuit)
    sampler = LossSampler(circuit, 0.0)
    batch = sampler.sample(n, m, 3, return_patterns=True)
    width = -(-n * m // 8)
    assert batch.det.shape == (sampler.num_detectors, width)
    assert batch.herald.shape == (model.num_measurements, width)
    assert batch.loss_patterns is not None and batch.loss_patterns.shape == (
        model.num_loss,
        -(-n // 8),
    )
    padded = (batch.det, batch.obs, batch.herald)
    for rows, count in [*((r, n * m) for r in padded), (batch.loss_patterns, n)]:
        if count % 8:
            assert not (rows[:, -1] >> (count % 8)).any(), "padding bits must be 0"
    pat = lost_events(batch)
    herald = batch.herald_bool().reshape(m, n, -1)
    want = (csr_matrix(model.measurement_to_loss, model.num_loss) @ pat.T.astype(np.int32)) > 0
    for j in range(m):
        np.testing.assert_array_equal(herald[j], want.T)
    np.testing.assert_array_equal(batch.pattern_index(), np.tile(np.arange(n), m))


def test_replicas_have_independent_noise() -> None:
    sampler = LossSampler(golden("midswap_mem_alt_d3_mix"), 0.05)
    batch = sampler.sample(256, 2, 9)
    det, herald = batch.det_bool().reshape(2, 256, -1), batch.herald_bool().reshape(2, 256, -1)
    assert (det[0] != det[1]).any() and (herald[0] != herald[1]).any()


def test_forced_patterns_need_not_be_multiple_of_8() -> None:
    circuit = golden("midswap_mem_alt_d3_mix")
    model = LossModel.from_circuit(circuit)
    rng = np.random.default_rng(1)
    forced = rng.random((13, model.num_loss)) < 0.05
    check_state_machine(circuit, forced, 13)
    batch = LossSampler(circuit, 0.0).sample(13, 2, 4, forced=forced, return_patterns=True)
    np.testing.assert_array_equal(lost_events(batch), forced)


def test_reference_sampler_contract() -> None:
    circuit = golden("midswap_mem_alt_d3_mix")
    fast, ref = LossSampler(circuit, 0.0), ReferenceSampler(circuit, 0.0)
    for attr in ("num_loss", "num_measurements", "num_detectors", "num_observables"):
        assert getattr(fast, attr) == getattr(ref, attr)
    forced = alternating(13, fast.num_loss)
    a = ref.sample(13, 3, 1, forced=forced, return_patterns=True)
    b = fast.sample(13, 3, 1, forced=forced, return_patterns=True)
    for field in ("det", "obs", "herald", "loss_patterns"):
        assert getattr(a, field).shape == getattr(b, field).shape, field
    np.testing.assert_array_equal(a.herald, b.herald)  # r = 0: heralds are exact
    np.testing.assert_array_equal(a.loss_patterns, b.loss_patterns)
    r1 = ref.sample(13, 3, 5)
    np.testing.assert_array_equal(r1.det, ref.sample(13, 3, 5).det)


def test_num_attributes_match_circuit() -> None:
    for name in (
        "midswap_cnot_alt_d3_mix",
        "rotated_tele_fixed_d3_mix",
        "midswap_mem_alt_d3_no_loss",
    ):
        circuit = golden(name)
        sampler = LossSampler(circuit, 0.0)
        assert sampler.num_detectors == circuit.num_detectors
        assert sampler.num_observables == circuit.num_observables
        assert sampler.num_measurements == circuit.num_measurements
        assert sampler.num_loss == LossModel.from_circuit(circuit).num_loss
        batch = sampler.sample(10, 1, 0)
        assert (batch.num_detectors, batch.num_observables) == (
            circuit.num_detectors,
            circuit.num_observables,
        )


@pytest.mark.parametrize(
    "text",
    [
        "H 0",
        "S 0",
        "CZ 0 1",
        "X 0",
        "M 0\nCX rec[-1] 1",
        "M !0",
        "MY 0",
        "RY 0",
        "MPP X0*X1",
        "MRX 0",
        "HERALDED_ERASE(0.1) 0",
        "OBSERVABLE_INCLUDE(0) X0",
        "X_ERROR[loss](0.1) 0",
        "CX[SHUTTLING_SWAP] 0 1",
    ],
)
def test_rejects_unsupported(text: str) -> None:
    with pytest.raises(ValueError, match=r"unsupported|only"):
        LossSampler(stim.Circuit("R 0 1\n" + text), 0.0)


def test_rejects_bad_arguments() -> None:
    sampler = LossSampler(stim.Circuit("R 0\nI_ERROR[loss](0.1) 0\nM 0"), 0.0)
    with pytest.raises(ValueError, match="herald_flip"):
        LossSampler(stim.Circuit("R 0"), 1.5)
    with pytest.raises(ValueError, match="uint64"):
        sampler.sample(8, 1, -1)
    with pytest.raises(ValueError, match="n_patterns"):
        sampler.sample(0, 1, 0)
    with pytest.raises(ValueError, match="shape"):
        sampler.sample(8, 1, 0, forced=np.zeros((8, 2), dtype=np.bool_))
