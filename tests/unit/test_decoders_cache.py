"""atomloss.decoders.cache: keys, atomic files, corruption recovery and concurrent writers."""

from __future__ import annotations

import dataclasses
import io
import multiprocessing
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit, exact_text
from atomloss.config.enums import Variant
from atomloss.decoders import cache as cache_module
from atomloss.decoders.cache import CACHE_ENV, PrepCache, cache_root

NOISE = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.0025,
    idle_loss=0.0015,
    herald_flip=0.002,
)
PARAMS = {"envelope": "remove_gates", "obs_index": 0, "version": 1}


def pauli_free_text(noise: NoiseRates) -> str:
    from atomloss.loss import LossModel

    bundle = build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, noise)
    return exact_text(LossModel.from_circuit(bundle.circuit).pauli_free_circuit)


def test_key_is_deterministic_and_sensitive() -> None:
    text = pauli_free_text(NOISE)
    key = PrepCache.key("event_rows", PARAMS, text)
    assert len(key) == 64 and key == PrepCache.key(
        "event_rows", dict(reversed(PARAMS.items())), text
    )
    assert key == PrepCache.key("event_rows", PARAMS, pauli_free_text(NOISE))  # rebuilt bundle
    assert key != PrepCache.key("event_rowz", PARAMS, text)
    assert key != PrepCache.key("event_rows", PARAMS | {"obs_index": 1}, text)
    assert key != PrepCache.key("event_rows", PARAMS, text + "\nTICK")
    with pytest.raises(ValueError):
        PrepCache.key("Bad-Kind", PARAMS, text)


def test_key_changes_with_error_model() -> None:
    """The key identifies the exact circuit text. (Products that do not depend on some rates
    pass a text without them: event rows use ``rows.structure_text``, see test_decoders_rows.)"""
    base = PrepCache.key("event_rows", PARAMS, pauli_free_text(NOISE))
    other = dataclasses.replace(NOISE, idle_loss=0.002)
    assert PrepCache.key("event_rows", PARAMS, pauli_free_text(other)) != base
    # A change below str()'s 6 significant digits still changes the key (exact text).
    tiny = dataclasses.replace(NOISE, loss=0.0025 * (1 + 1e-9))
    bundle_a = build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, NOISE)
    bundle_b = build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, tiny)
    assert str(bundle_a.circuit) == str(bundle_b.circuit)
    assert PrepCache.key("event_rows", PARAMS, pauli_free_text(tiny)) != base


def test_root_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "c"))
    assert cache_root() == tmp_path / "c"
    assert PrepCache().directory == tmp_path / "c" / "prep"
    monkeypatch.delenv(CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_root() == tmp_path / "xdg" / "atomloss"


def test_get_or_build_builds_once(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path)
    calls: list[int] = []

    def build() -> dict[str, np.ndarray]:
        calls.append(1)
        return {"a": np.arange(5), "s": np.asarray("pauli"), "f": np.array([0.5, 0.25])}

    first = cache.get_or_build("kind_a", PARAMS, "circuit", build)
    second = cache.get_or_build("kind_a", PARAMS, "circuit", build)
    assert len(calls) == 1
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert str(second["s"]) == "pauli"
    path = cache.path("kind_a", PrepCache.key("kind_a", PARAMS, "circuit"))
    assert path.is_file() and path.parent.parent.name == "kind_a"
    assert path.parent.name == path.stem[:2]
    assert cache.entries() == [path] == cache.entries("kind_a")
    assert not list(path.parent.glob("*.tmp"))
    assert cache.clear() == 1 and not path.exists()


def _bad_header_npz() -> bytes:
    """A well-formed zip whose ``.npy`` member has an unparsable header (numpy raises
    ``tokenize.TokenError``, not ValueError, for an unterminated string literal)."""
    header = b"{'descr': '<i8, 'fortran_order': False, 'shape': (1,), }"
    header += b" " * (63 - (10 + len(header)) % 64) + b"\n"
    member = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + bytes(8)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.npy", member)
    return buf.getvalue()


@pytest.mark.parametrize("damage", ["truncate", "garbage", "foreign", "header"])
def test_corrupted_file_is_rebuilt(tmp_path: Path, damage: str) -> None:
    cache = PrepCache(tmp_path)
    key = PrepCache.key("kind_b", PARAMS, "circuit")
    path = cache.save("kind_b", key, {"a": np.arange(3)})
    if damage == "truncate":
        path.write_bytes(path.read_bytes()[:40])
    elif damage == "garbage":
        path.write_bytes(b"not a zip file")
    elif damage == "header":
        path.write_bytes(_bad_header_npz())
    else:  # a valid archive written for another key
        other = PrepCache.key("kind_b", PARAMS, "other")
        os.replace(cache.save("kind_b", other, {"a": np.arange(9)}), path)
    with pytest.warns(RuntimeWarning):
        assert cache.load("kind_b", key) is None
    with pytest.warns(RuntimeWarning, match="rebuilding"):
        out = cache.get_or_build("kind_b", PARAMS, "circuit", lambda: {"a": np.arange(4)})
    np.testing.assert_array_equal(out["a"], np.arange(4))
    np.testing.assert_array_equal(
        cache.get_or_build("kind_b", PARAMS, "circuit", dict)["a"], out["a"]
    )


def test_unusable_root_builds_without_caching(tmp_path: Path) -> None:
    """A cache that cannot be written (here: its root is a file) never fails the build."""
    (tmp_path / "file").write_text("")
    cache = PrepCache(tmp_path / "file" / "cache")
    calls: list[int] = []

    def build() -> dict[str, np.ndarray]:
        calls.append(1)
        return {"a": np.arange(4)}

    with pytest.warns(RuntimeWarning, match="not cached"):
        out = cache.get_or_build("kind_e", PARAMS, "circuit", build)
    np.testing.assert_array_equal(out["a"], np.arange(4))
    assert calls == [1] and cache.entries() == []


def test_failed_save_keeps_the_product(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write error (e.g. a full disk) after building warns and returns the product."""
    cache = PrepCache(tmp_path)

    def full_disk(*_: object, **__: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cache, "save", full_disk)
    with pytest.warns(RuntimeWarning, match="not cached"):
        out = cache.get_or_build("kind_f", PARAMS, "circuit", lambda: {"a": np.arange(2)})
    np.testing.assert_array_equal(out["a"], np.arange(2))
    assert not list(tmp_path.rglob("*.npz")) and not list(tmp_path.rglob("*.tmp"))


def test_save_rejects_pickle_and_reserved_names(tmp_path: Path) -> None:
    cache = PrepCache(tmp_path)
    with pytest.raises(TypeError):
        cache.save("kind_c", "0" * 64, {"a": np.array([object()])})
    with pytest.raises(ValueError):
        cache.save("kind_c", "0" * 64, {"__key__": np.arange(2)})
    assert cache.load("kind_c", "0" * 64) is None  # missing: no warning


def _worker(root: str, log: str, barrier: multiprocessing.synchronize.Barrier, queue) -> None:  # type: ignore[name-defined]
    cache = PrepCache(root)

    def build() -> dict[str, np.ndarray]:
        with open(log, "a") as f:
            f.write(f"{os.getpid()}\n")
        time.sleep(0.3)
        return {"a": np.arange(100_000), "pid": np.asarray(os.getpid())}

    barrier.wait()
    out = cache.get_or_build("kind_d", PARAMS, "shared circuit", build)
    queue.put((int(out["pid"]), int(out["a"].sum())))


def test_concurrent_writers_build_once(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("fork")
    n = 6
    barrier = ctx.Barrier(n)
    queue = ctx.Queue()
    log = tmp_path / "builds.log"
    procs = [
        ctx.Process(target=_worker, args=(str(tmp_path), str(log), barrier, queue))
        for _ in range(n)
    ]
    for p in procs:
        p.start()
    results = [queue.get(timeout=60) for _ in range(n)]
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert len(log.read_text().split()) == 1  # one builder; the others waited and loaded
    assert len(set(results)) == 1
    assert results[0][1] == sum(range(100_000))


def test_module_constants() -> None:
    assert cache_module.CACHE_SCHEMA >= 1
    assert repr(PrepCache("/tmp/x")) == "PrepCache('/tmp/x')"
