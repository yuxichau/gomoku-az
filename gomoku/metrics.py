"""Persistent metrics log: one JSON row per iteration.

Written to ``runs/<name>/metrics.jsonl`` so the dashboard still has the whole
history after the training process is killed, a laptop sleeps, or the machine
reboots.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


class MetricsLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: dict) -> dict:
        row = {"t": round(time.time(), 3), **row}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row


def read_metrics(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a partially written last line is not fatal
    return out


def list_runs(root: str | Path = ".") -> list[str]:
    p = Path(root) / "runs"
    if not p.exists():
        return []
    return sorted(d.name for d in p.iterdir() if d.is_dir() and (d / "metrics.jsonl").exists())
