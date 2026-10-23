"""Result-file I/O: atomic JSON save/load and the config → result path mapping."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

from atomloss.results.schema import ResultFile, ResultFormatError
from atomloss.util.atomic import atomic_open

__all__ = [
    "ResultPathWarning",
    "json_default",
    "load_result",
    "result_path",
    "save_result",
    "shots_dir",
    "strict_json_loads",
]


class ResultPathWarning(UserWarning):
    """A config outside the configs root was mapped to ``results_root/<stem>.json``."""


def json_default(obj: Any) -> Any:
    """``json`` fallback for numpy scalars and arrays (anything with ``tolist``)."""
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name} (NaN/Infinity are not allowed)")


def strict_json_loads(text: str | bytes) -> Any:
    """``json.loads`` that rejects the non-standard ``NaN`` / ``Infinity`` tokens."""
    return json.loads(text, parse_constant=_reject_constant)


def save_result(result: ResultFile, path: str | os.PathLike[str]) -> None:
    """Validate ``result`` and write it as strict JSON (no NaN/inf) via a temp file +
    ``os.replace``.

    On any error the previous file at ``path`` (if any) is left untouched.
    """
    result.validate()
    data = result.to_dict()
    text = json.dumps(data, indent=1, allow_nan=False, default=json_default) + "\n"
    with atomic_open(path, "wb") as f:
        f.write(text.encode())


def load_result(path: str | os.PathLike[str]) -> ResultFile:
    """Load and validate a ``atomloss.result/1`` file (strict JSON: no NaN/Infinity)."""
    try:
        data = strict_json_loads(Path(path).read_bytes())
    except ValueError as exc:
        raise ResultFormatError(f"{path}: invalid JSON: {exc}") from None
    return ResultFile.from_dict(data)


def result_path(
    config_path: str | os.PathLike[str],
    configs_root: str | os.PathLike[str],
    results_root: str | os.PathLike[str],
) -> Path:
    """Result JSON of a config: its path relative to ``configs_root`` mirrored under
    ``results_root`` with suffix ``.json``.

    A config outside ``configs_root`` maps to ``results_root/<stem>.json`` with a
    :class:`ResultPathWarning` (never next to the config itself).
    """
    config_path = Path(config_path)
    results_root = Path(results_root)
    rel = _relative_to(config_path, Path(configs_root))
    if rel is None:
        target = results_root / f"{config_path.stem}.json"
        warnings.warn(
            f"config {config_path} is outside the configs root {configs_root}; "
            f"writing results to {target}",
            ResultPathWarning,
            stacklevel=2,
        )
        return target
    return results_root / rel.with_suffix(".json")


def shots_dir(result: str | os.PathLike[str]) -> Path:
    """Directory of the optional per-shot output of a result file: ``<stem>.shots/``."""
    result = Path(result)
    return result.with_name(f"{result.stem}.shots")


def _relative_to(path: Path, root: Path) -> Path | None:
    # Lexical absolute paths first (keeps symlinked config trees mirrored as given), then real paths.
    for p, r in (
        (Path(os.path.abspath(path)), Path(os.path.abspath(root))),
        (path.resolve(), root.resolve()),
    ):
        if p.is_relative_to(r) and p != r:
            return p.relative_to(r)
    return None
