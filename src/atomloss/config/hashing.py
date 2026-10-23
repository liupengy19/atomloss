"""Content hashes of configs: ``"sha256:<hex>"`` over canonical JSON of ``Config.to_dict()``.

- ``config_hash``: everything except [meta] and [runtime] (physics, sweep, sampling, stopping,
  decoders). Equal hashes mean the run would produce the same result file.
- ``physics_hash``: only what determines the sample stream ({schema, code, noise, ablation,
  sampling}); configs that differ in sweep, stopping or decoders share samples point by point.
- ``decoder_hash``: physics plus one decoder's table, i.e. what fixes that decoder's predictions.
"""

from __future__ import annotations

import hashlib
import json
import operator
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any

from atomloss.config.schema import enum_token

if TYPE_CHECKING:
    from atomloss.config.schema import Config

UNHASHED_SECTIONS = ("meta", "runtime")
PHYSICS_SECTIONS = ("schema", "code", "noise", "ablation", "sampling")


def _default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    if isinstance(obj, Enum):
        return enum_token(obj)
    if hasattr(obj, "__index__"):  # numpy integers
        return operator.index(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON serializable")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, floats via repr, no NaN/inf."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_default,
    )


def digest(obj: Any) -> str:
    """``"sha256:<hex>"`` of ``canonical_json(obj)``."""
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def config_hash(cfg: Config) -> str:
    data = cfg.to_dict()
    return digest({k: v for k, v in data.items() if k not in UNHASHED_SECTIONS})


def physics_hash(cfg: Config) -> str:
    data = cfg.to_dict()
    return digest({k: data[k] for k in PHYSICS_SECTIONS})


def decoder_hash(cfg: Config, label: str) -> str:
    if label not in cfg.decoders:
        raise KeyError(f"no decoder {label!r}; config has {', '.join(cfg.decoders)}")
    data = cfg.to_dict()
    return digest({**{k: data[k] for k in PHYSICS_SECTIONS}, "decoder": data["decoders"][label]})
