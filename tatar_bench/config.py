from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def dump_yaml(path: str | Path, data: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def get_api_key(cfg: dict[str, Any]) -> str | None:
    api = cfg.get("api", {})
    direct = api.get("api_key")
    if direct:
        return str(direct)
    env_name = api.get("api_key_env")
    if env_name:
        return os.environ.get(str(env_name)) or None
    return None


def as_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)
