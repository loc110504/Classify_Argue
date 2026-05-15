from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigNode(dict):
    """Dict with attribute-style access for nested configuration."""

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, ConfigNode):
            value = ConfigNode(value)
            self[item] = value
        return value

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def load_config(path: str | Path) -> ConfigNode:
    cfg_path = _resolve_config_path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        data: Dict[str, Any] = yaml.safe_load(f)
    return ConfigNode(data)


def _resolve_config_path(path: str | Path) -> Path:
    """Resolve config path from common run locations in this repository."""
    candidate = Path(path)

    if candidate.is_absolute() and candidate.exists():
        return candidate

    search_paths = []
    if candidate.exists():
        search_paths.append(candidate)

    repo_root = Path(__file__).resolve().parents[2]
    search_paths.extend(
        [
            repo_root / candidate,
            repo_root / "src" / candidate,
            repo_root / "deep_arguing_mnist_specs" / "deep_arguing_mnist_specs" / candidate,
            repo_root / "src" / "configs" / candidate.name,
        ]
    )

    for p in search_paths:
        if p.exists():
            return p

    checked = "\n".join(f"- {p}" for p in search_paths)
    raise FileNotFoundError(f"Could not find config file '{path}'. Checked:\n{checked}")
