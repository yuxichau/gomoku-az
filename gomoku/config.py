"""Config loading: YAML file merged over built-in defaults."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "board_size": 15,
    "net": {
        "blocks": 4,
        "channels": 96,
        "dilations": [1, 2, 4],
        "aux": False,
    },
    "mcts": {
        "cpuct": 1.4,
        "batch": 32,
        "dirichlet_alpha": 0.15,
        "dirichlet_eps": 0.25,
        "vloss": 1.0,
        "capacity_sims": 4096,
    },
    "selfplay": {
        "sims": 400,
        "temperature_moves": 12,
        "temperature_final": 0.0,
        "resign_threshold": -0.97,
        "resign_plies": 4,
        "resign_check_prob": 0.10,
        "max_game_moves": 225,
        "workers": 1,
        "tta": 1,
    },
    "train": {
        "batch_size": 128,
        "lr": 2.0e-3,
        "weight_decay": 1.0e-4,
        "buffer_positions": 600_000,
        "min_positions": 8_000,
        "steps_per_iter": 400,
        "epochs_per_iter": 1,
        "aux_weight": 0.1,
        "policy_weight": 1.0,
        "value_weight": 1.0,
        "symmetry_augment": True,
        "recent_bias": 0.0,
        "lr_decay_every": 20,
        "lr_decay": 0.85,
    },
    "run": {
        "name": "main",
        "iterations": 100,
        "games_per_iter": 200,
        "checkpoint_every": 5,
        "eval_every": 10,
        "eval_games": 100,
        "eval_sims": 200,
        "save_buffer": True,
        "minutes_per_iter": 0.0,
        "seed": 0,
    },
    "play": {
        "sims": 400,
        "host": "127.0.0.1",
        "port": 8765,
    },
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


def save_json(obj, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
