"""Batch planning for ``atomloss batch``: inputs -> configs -> what to do with each config.

Inputs are config paths, globs (``*``, ``?``, ``[...]``; ``**`` recurses), directories (every
``*.toml`` below) and manifests (``.txt``): one path, glob, directory or manifest per line,
relative to the manifest's directory, ``#`` starts a comment. Configs are deduplicated by resolved
path, keeping the first occurrence.

Every config is loaded and checked before anything runs (:func:`plan_batch`), and gets one
:class:`Action`:

- ``new``: no result yet (also a partial result without its ledger: the engine keeps it as
  ``.bak`` and starts afresh);
- ``resume``: a partial result or a ledger of this config (``retry_failed`` also retries its
  failed points);
- ``skip_done``: the result is complete (every point of the config present with status ``done``,
  ``max_shots`` or ``max_time``) and its ``config_hash`` equals the config's; with
  ``skip_existing=False`` such configs are ``rerun`` from scratch instead;
- ``skip_failed`` / ``retry``: complete except for failed points, without / with
  ``retry_failed``;
- stale (a result or ledger whose ``config_hash`` differs, an unreadable result, or a result of
  another sample layout, ``rng_layout`` other than ``RNG_LAYOUT``):
  ``on_stale="error"`` -> ``stale`` (the batch refuses to start), ``"rerun"`` -> ``rerun``
  (from scratch; old result and ledger kept as ``.bak``), ``"skip"`` -> ``skip_stale``;
- ``invalid``: the input or config is unusable (missing file, glob without match, config error,
  result path shared with another config, ledger in use by another run).

Warnings of loading a config (``ConfigWarning``, e.g. Envelope-MLE beyond its loss-pattern limit,
and ``ResultPathWarning``) become the item's ``notes``, and so does an Envelope-Matching decoder
without weights for some swept distance of a config with loss (it decodes them with the default
weights; ``atomloss tune`` fits them).

Stdlib only (no numpy, stim or solvers).
"""

from __future__ import annotations

import glob
import os
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from atomloss.results.io import ResultPathWarning, load_result, result_path, strict_json_loads
from atomloss.results.ledger import ledger_locked, ledger_path

if TYPE_CHECKING:
    from atomloss.config import Config
    from atomloss.results import ResultFile

__all__ = [
    "RUN_ACTIONS",
    "Action",
    "BatchItem",
    "OnStale",
    "expand_inputs",
    "plan_batch",
    "read_manifest",
]

type Action = Literal[
    "new", "resume", "rerun", "retry", "skip_done", "skip_failed", "skip_stale", "stale", "invalid"
]
type OnStale = Literal["error", "rerun", "skip"]

RUN_ACTIONS: Final = ("new", "resume", "rerun", "retry")
_FINISHED: Final = frozenset({"done", "max_shots", "max_time"})
_GLOB_CHARS: Final = frozenset("*?[")


@dataclass(frozen=True, slots=True)
class BatchItem:
    """One input config and what the batch does with it."""

    path: Path
    action: Action
    reason: str = ""
    cfg: Config | None = None
    out: Path | None = None
    existing: ResultFile | None = None  # the result file found at ``out`` (if readable)
    notes: tuple[str, ...] = ()  # warnings: config warnings, a config outside the configs root

    @property
    def runs(self) -> bool:
        return self.action in RUN_ACTIONS


# ------------------------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------------------------


def read_manifest(path: str | os.PathLike[str]) -> list[tuple[int, str]]:
    """``(line number, entry)`` of a manifest: comments (``#``) and blank lines dropped."""
    entries: list[tuple[int, str]] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        text = line.split("#", 1)[0].strip()
        if text:
            entries.append((lineno, text))
    return entries


def expand_inputs(
    inputs: Iterable[str | os.PathLike[str]], *, base: Path | None = None
) -> tuple[list[Path], list[tuple[str, str]]]:
    """Config paths of ``inputs`` (see the module docstring) and ``(input, error)`` pairs.

    Relative inputs are relative to ``base`` (default: the working directory).
    """
    expander = _Expander()
    expander.expand([str(i) for i in inputs], base or Path.cwd(), "", ())
    return expander.paths, expander.errors


class _Expander:
    def __init__(self) -> None:
        self.paths: list[Path] = []
        self.errors: list[tuple[str, str]] = []
        self._seen: set[Path] = set()

    def add(self, path: Path) -> None:
        key = path.resolve()
        if key not in self._seen:
            self._seen.add(key)
            self.paths.append(path)

    def expand(
        self, entries: Sequence[str], base: Path, origin: str, manifests: tuple[Path, ...]
    ) -> None:
        for entry in entries:
            where = f"{origin}{entry}"
            candidate = Path(os.path.expanduser(entry))
            full = candidate if candidate.is_absolute() else base / candidate
            if _GLOB_CHARS & set(entry):
                matches = sorted(Path(m) for m in glob.glob(str(full), recursive=True))
                matches = [m for m in matches if m.is_file()]
                if not matches:
                    self.errors.append((where, "glob matches no file"))
                for match in matches:
                    self.file(match, where, manifests)
            elif full.is_dir():
                found = sorted(p for p in full.rglob("*.toml") if p.is_file())
                if not found:
                    self.errors.append((where, "directory holds no *.toml"))
                for p in found:
                    self.add(p)
            elif full.is_file():
                self.file(full, where, manifests)
            else:
                self.errors.append((where, "no such file"))

    def file(self, path: Path, where: str, manifests: tuple[Path, ...]) -> None:
        if path.suffix != ".txt":
            self.add(path)
            return
        key = path.resolve()
        if key in manifests:
            self.errors.append((where, "manifest includes itself"))
            return
        try:
            lines = read_manifest(path)
        except (OSError, UnicodeDecodeError) as exc:
            self.errors.append((where, f"cannot read manifest: {exc}"))
            return
        for lineno, entry in lines:
            self.expand([entry], path.parent, f"{path}:{lineno}: ", (*manifests, key))


# ------------------------------------------------------------------------------------------------
# Planning
# ------------------------------------------------------------------------------------------------


def plan_batch(
    paths: Iterable[Path],
    *,
    configs_root: Path,
    results_root: Path,
    skip_existing: bool = True,
    on_stale: OnStale = "error",
    retry_failed: bool = False,
    input_errors: Iterable[tuple[str, str]] = (),
) -> list[BatchItem]:
    """Load and check every config (see the module docstring); ``input_errors`` (from
    :func:`expand_inputs`) become ``invalid`` items first."""
    from atomloss.config import ConfigError, ConfigWarning, config_hash, load_config
    from atomloss.sim.plan import LoopSchedule

    items = [BatchItem(Path(where), "invalid", error) for where, error in input_errors]
    owners: dict[Path, Path] = {}
    for path in paths:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                cfg = load_config(path)
                s = cfg.sampling
                LoopSchedule(cfg.stopping, s.shots_per_pattern, s.block_patterns)
            except ConfigError as exc:
                items.append(BatchItem(path, "invalid", f"config error: {exc}"))
                continue
            except ValueError as exc:
                items.append(BatchItem(path, "invalid", f"config error: {exc}"))
                continue
            except OSError as exc:
                items.append(BatchItem(path, "invalid", f"cannot read: {exc.strerror or exc}"))
                continue
            out = result_path(path, configs_root, results_root)
        noted = (ResultPathWarning, ConfigWarning)  # shown with the plan, not lost
        notes = tuple(
            dict.fromkeys(str(w.message) for w in caught if issubclass(w.category, noted))
        ) + tuple(_missing_weights(cfg))
        key = out.resolve()
        if key in owners:
            reason = f"same result path {out} as {owners[key]}"
            items.append(BatchItem(path, "invalid", reason, cfg, out, notes=notes))
            continue
        owners[key] = path
        item = _classify(path, cfg, config_hash(cfg), out, skip_existing, on_stale, retry_failed)
        items.append(item if not notes else _with_notes(item, notes))
    return items


def _missing_weights(cfg: Config) -> list[str]:
    """Notes on Envelope-Matching decoders without weights for some swept distance (only with
    loss: without loss channels the weights change nothing)."""
    from atomloss.config import EnvelopeMatchingConfig
    from atomloss.config.decoders import DEFAULT_MATCHING_WEIGHTS

    if cfg.noise.loss == 0 and cfg.noise.idle_loss == 0:
        return []
    notes: list[str] = []
    for label, dcfg in cfg.decoders.items():
        if not isinstance(dcfg, EnvelopeMatchingConfig):
            continue
        missing = [d for d in cfg.sweep.distances if d not in dcfg.weights]
        if missing:
            w_time, w_space = DEFAULT_MATCHING_WEIGHTS
            notes.append(
                f"decoders.{label}: no Envelope-Matching weights for d = "
                f"{', '.join(map(str, missing))}; the defaults w_time = {w_time}, w_space = "
                f"{w_space} will be used (tune them with 'atomloss tune')"
            )
    return notes


def _with_notes(item: BatchItem, notes: tuple[str, ...]) -> BatchItem:
    return BatchItem(
        item.path, item.action, item.reason, item.cfg, item.out, item.existing, item.notes + notes
    )


def _classify(
    path: Path,
    cfg: Config,
    chash: str,
    out: Path,
    skip_existing: bool,
    on_stale: OnStale,
    retry_failed: bool,
) -> BatchItem:
    def item(action: Action, reason: str, existing: ResultFile | None = None) -> BatchItem:
        return BatchItem(path, action, reason, cfg, out, existing)

    def stale(reason: str, existing: ResultFile | None = None) -> BatchItem:
        if on_stale == "rerun":
            return item("rerun", f"stale ({reason}): rerun from scratch", existing)
        if on_stale == "skip":
            return item("skip_stale", f"stale ({reason})", existing)
        return item("stale", reason, existing)

    ledger = ledger_path(out)
    header = None
    if ledger.exists():
        if ledger_locked(ledger):
            return item("invalid", f"ledger {ledger} is in use by another run")
        header = _ledger_header(ledger)
        if header is False:
            return stale("unreadable ledger")
        if header is not None and header.get("config_hash") != chash:
            return stale("its ledger belongs to another config")
    if not out.exists():
        if header is not None:
            return item("resume", "ledger without a result file")
        return item("new", "")
    try:
        existing = load_result(out)
    except (OSError, ValueError) as exc:
        return stale(f"unreadable result: {str(exc).splitlines()[0]}")
    layout = _current_rng_layout()
    if existing.rng_layout != layout:
        reason = (
            f"the result has another sample layout (rng_layout {existing.rng_layout}, runs "
            f"write {layout})"
        )
        return stale(reason, existing)
    if existing.config_hash != chash:
        return stale("the result belongs to another config", existing)
    statuses = {pt.key: pt.status for pt in existing.points}
    wanted = [(pt.d, pt.p_index) for pt in cfg.points()]
    finished = all(statuses.get(key) in _FINISHED | {"failed"} for key in wanted)
    if header is None and not finished:
        return item("new", "partial result without its ledger: starts afresh", existing)
    if not finished:
        return item("resume", "partial result", existing)
    failed = sum(1 for key in wanted if statuses[key] == "failed")
    if failed:
        if retry_failed:
            return item("retry", f"retrying {failed} failed point(s)", existing)
        return item("skip_failed", f"{failed} failed point(s) (use --retry-failed)", existing)
    if skip_existing:
        return item("skip_done", f"complete ({existing.status})", existing)
    return item("rerun", "complete: rerun from scratch (--no-skip-existing)", existing)


def _current_rng_layout() -> int:
    from atomloss.sim.seeds import RNG_LAYOUT  # numpy: imported only when a result exists

    return RNG_LAYOUT


def _ledger_header(path: Path) -> dict[str, object] | Literal[False] | None:
    """The header record of a ledger (first line); None for an empty ledger (or one with a torn
    first line, which the engine starts afresh), False if it is not a ledger."""
    try:
        with open(path, "rb") as f:
            line = f.readline()
    except OSError:
        return False
    if not line.endswith(b"\n"):
        return None
    try:
        record = strict_json_loads(line)
    except ValueError:
        return False
    if not isinstance(record, dict) or record.get("t") != "header":
        return False
    return record
