"""Config files (schema ``atomloss/1``): strict loading, normalization, hashing and expansion.

Stdlib-only: importing this package never imports numpy, stim or any solver.
"""

from __future__ import annotations

from atomloss.config.decoders import (
    DECODER_CONFIGS,
    AverageMLEConfig,
    DecoderBase,
    DecoderConfig,
    EnvelopeBPConfig,
    EnvelopeMatchingConfig,
    EnvelopeMLEConfig,
    MarginalMatchingConfig,
    MilpParams,
    NaiveMatchingConfig,
)
from atomloss.config.expand import Point
from atomloss.config.hashing import canonical_json, config_hash, decoder_hash, physics_hash
from atomloss.config.loader import config_from_dict, dump_toml, load_config, save_config
from atomloss.config.schema import (
    SCHEMA,
    AblationSpec,
    CodeSpec,
    Config,
    ConfigError,
    ConfigWarning,
    Meta,
    PatternSpec,
    RuntimeSpec,
    SamplingSpec,
    StoppingSpec,
    SweepSpec,
)

__all__ = [
    "DECODER_CONFIGS",
    "SCHEMA",
    "AblationSpec",
    "AverageMLEConfig",
    "CodeSpec",
    "Config",
    "ConfigError",
    "ConfigWarning",
    "DecoderBase",
    "DecoderConfig",
    "EnvelopeBPConfig",
    "EnvelopeMLEConfig",
    "EnvelopeMatchingConfig",
    "MarginalMatchingConfig",
    "Meta",
    "MilpParams",
    "NaiveMatchingConfig",
    "PatternSpec",
    "Point",
    "RuntimeSpec",
    "SamplingSpec",
    "StoppingSpec",
    "SweepSpec",
    "canonical_json",
    "config_from_dict",
    "config_hash",
    "decoder_hash",
    "dump_toml",
    "load_config",
    "physics_hash",
    "save_config",
]
