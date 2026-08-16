"""Configuration loading.

Precedence, lowest to highest:

1. ``configs/config.yaml``          - committed defaults
2. ``configs/local.yaml``           - machine-specific, gitignored
3. ``CREDIT_RISK_*`` env variables  - CI / container overrides

The loader resolves every path in ``paths`` to an absolute path so that
scripts behave identically regardless of the working directory they are
invoked from.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
# The economic assumptions live in their own committed file so that the lending
# policy can be changed - and reviewed in a diff - without touching anything
# else. Merged over config.yaml, and overridden in turn by local.yaml.
ECONOMICS_CONFIG_PATH = PROJECT_ROOT / "configs" / "economics.yaml"
LOCAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "local.yaml"
ENV_PREFIX = "CREDIT_RISK_"


class Config(dict):
    """A dict with dotted-path access.

    ``cfg["business.margin_rate"]`` and ``cfg.get("business.margin_rate")``
    both work, which keeps call sites readable without pulling in a
    dependency such as OmegaConf.
    """

    def __getitem__(self, key: str) -> Any:
        if "." not in key:
            return super().__getitem__(key)
        node: Any = self
        for part in key.split("."):
            node = dict.__getitem__(node, part) if isinstance(node, Config) else node[part]
        return node

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        try:
            return self[key]
        except (KeyError, TypeError):
            return default


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` without mutating either."""
    out = deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _coerce(text: str) -> Any:
    """Parse an environment-variable string using YAML scalar rules."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def _apply_env_overrides(cfg: dict) -> dict:
    """Apply ``CREDIT_RISK_SECTION__KEY=value`` style overrides.

    Double underscore separates nesting levels, so
    ``CREDIT_RISK_BUSINESS__MARGIN_RATE=0.09`` sets ``business.margin_rate``.
    """
    out = deepcopy(cfg)
    for env_key, raw in os.environ.items():
        if not env_key.startswith(ENV_PREFIX):
            continue
        path = env_key[len(ENV_PREFIX) :].lower().split("__")
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):  # a scalar blocks the path; skip
                break
        else:
            node[path[-1]] = _coerce(raw)
    return out


def _resolve_paths(cfg: dict) -> dict:
    """Make every entry under ``paths`` absolute.

    ``data_root`` is resolved first; the other data paths are re-anchored
    underneath it so pointing ``data_root`` at an external drive moves
    raw/interim/processed together.
    """
    out = deepcopy(cfg)
    paths = out.setdefault("paths", {})

    data_root = Path(paths.get("data_root", "data"))
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    paths["data_root"] = str(data_root)

    for key in ("raw", "interim", "processed"):
        # A relative value like "data/raw" is re-anchored to data_root as
        # "<data_root>/raw"; an absolute value is respected verbatim.
        value = Path(paths.get(key, f"data/{key}"))
        paths[key] = str(value) if value.is_absolute() else str(data_root / value.name)

    for key in ("models", "reports", "figures", "metrics"):
        value = Path(paths.get(key, key))
        paths[key] = str(value) if value.is_absolute() else str(PROJECT_ROOT / value)

    return out


def load_config(path: str | Path | None = None, *, use_local: bool = True) -> Config:
    """Load the merged configuration."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    if path is None and ECONOMICS_CONFIG_PATH.exists():
        with open(ECONOMICS_CONFIG_PATH, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})

    if use_local and path is None and LOCAL_CONFIG_PATH.exists():
        with open(LOCAL_CONFIG_PATH, encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})

    cfg = _apply_env_overrides(cfg)
    cfg = _resolve_paths(cfg)
    return _to_config(cfg)


def _to_config(node: Any) -> Any:
    if isinstance(node, dict):
        return Config({k: _to_config(v) for k, v in node.items()})
    if isinstance(node, list):
        return [_to_config(v) for v in node]
    return node


def ensure_dirs(cfg: Config) -> None:
    """Create every directory referenced by ``paths``."""
    for key in ("raw", "interim", "processed", "models", "reports", "figures", "metrics"):
        Path(cfg[f"paths.{key}"]).mkdir(parents=True, exist_ok=True)
