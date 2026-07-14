"""Configuration loading utilities.

All experiments are driven by YAML files under `configs/`. This module loads a
YAML file into a dot-accessible `ConfigDict`, and supports command-line
overrides of the form `key.subkey=value` so ablations do not require editing
YAML files by hand.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


class ConfigDict(dict):
    """A dict that also supports attribute-style access, recursively."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return _wrap(value)

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def to_dict(self) -> dict:
        return _unwrap(self)


def _wrap(value: Any) -> Any:
    if isinstance(value, dict) and not isinstance(value, ConfigDict):
        return ConfigDict(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrap(v) for v in value]
    return value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> ConfigDict:
    """Load a YAML config file and apply optional `key.subkey=value` overrides."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = ConfigDict(_wrap(raw))
    cfg["config_path"] = str(path)
    if overrides:
        for override in overrides:
            _apply_override(cfg, override)
    return cfg


def _apply_override(cfg: ConfigDict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override '{override}' must be of the form key.subkey=value")
    key_path, raw_value = override.split("=", 1)
    keys = key_path.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], dict):
            node[key] = ConfigDict()
        node = node[key]
    node[keys[-1]] = _coerce(raw_value)


def _coerce(raw_value: str) -> Any:
    """Best-effort string -> Python scalar coercion for CLI overrides."""
    lowered = raw_value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none", "~"):
        return None
    try:
        return int(raw_value)
    except ValueError:
        pass
    try:
        return float(raw_value)
    except ValueError:
        pass
    return raw_value


def save_config(cfg: ConfigDict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_unwrap(copy.deepcopy(cfg)), f, sort_keys=False)
