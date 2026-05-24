#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tatar_bench.config import load_config


def repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def download_openlid(cfg: dict[str, Any], overwrite: bool) -> None:
    assets = cfg["assets"]
    downloads = cfg["downloads"]
    dst = repo_path(assets["openlid_model_path"])
    if dst.exists() and not overwrite:
        print(f"[skip] OpenLID already exists: {dst}")
        return

    repo_id = downloads.get("openlid_repo_id", "HPLT/OpenLID-v3")
    local_dir = repo_path(downloads.get("openlid_local_dir") or dst.parent)
    hf_token = downloads.get("hf_token")
    local_dir.mkdir(parents=True, exist_ok=True)

    cmd = ["hf", "download", repo_id, "--local-dir", str(local_dir)]
    if hf_token:
        cmd.extend(["--token", str(hf_token)])

    print(f"[hf] {' '.join(cmd[:4])} {cmd[4]}")
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise SystemExit("Missing dependency: hf CLI. Run: pip install -r requirements.txt") from exc

    if not dst.exists():
        raise SystemExit(
            f"OpenLID download finished, but expected model file is missing: {dst}. "
            f"Check downloads.openlid_repo_id and assets.openlid_model_path."
        )

    meta = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "model_path": str(dst),
    }
    (dst.parent / "_download_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-openlid", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if not args.skip_openlid:
        download_openlid(cfg, args.overwrite)

    print("[done]")


if __name__ == "__main__":
    main()
