"""Save run results with enough metadata to trust them later."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"


def run_dir(lab: str, tag: str | None = None) -> Path:
    """``results/<lab>/<timestamp>[-tag]/``, created."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS / lab / (f"{stamp}-{tag}" if tag else stamp)
    path.mkdir(parents=True, exist_ok=True)
    return path


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def metadata(**extra) -> dict:
    from lethe.env import describe

    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_sha(), **describe(), **extra}


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def torch_version() -> str:
    return torch.__version__
