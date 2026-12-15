"""Head-to-head evaluation between checkpoints or baselines.

    python -m gomoku.evaluate --a runs/main/ckpt/gen_0020 --b greedy --games 100
    python -m gomoku.evaluate --a runs/main/ckpt/gen_0020 --b runs/main/ckpt/gen_0010
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .arena import play_match
from .config import load_config
from .mcts import MCTS, NetEvaluator
from .network import load_checkpoint, pick_device
from .opponents import GreedyAgent, NetAgent, RandomAgent


def make(spec: str, cfg: dict, device, sims: int):
    if spec == "greedy":
        return GreedyAgent(noise=0.05), 0
    if spec == "random":
        return RandomAgent(), 0
    net, net_cfg, meta = load_checkpoint(spec, device)
    net.eval()
    c = dict(cfg)
    c["mcts"] = dict(cfg["mcts"])
    c["mcts"]["capacity_sims"] = max(int(cfg["mcts"]["capacity_sims"]), sims)
    mcts = MCTS(NetEvaluator(net, device, cfg["selfplay"]["tta"]), c)
    return NetAgent(mcts, name=Path(spec).name), sims


def elo_text(score: float) -> str:
    eps = 0.5 / 1000.0  # treat a shutout as at most this, for display only
    s = min(max(score, eps), 1.0 - eps)
    return f"{-400.0 * math.log10(1.0 / s - 1.0):+.0f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="checkpoint path or greedy/random")
    ap.add_argument("--b", default="greedy")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--sims-a", type=int, default=None)
    ap.add_argument("--sims-b", type=int, default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    device = pick_device(args.device)
    sa = args.sims_a or args.sims
    sb = args.sims_b or args.sims
    a, sa = make(args.a, cfg, device, sa)
    b, sb = make(args.b, cfg, device, sb)

    res = play_match(a, b, args.games, sims_a=sa, sims_b=sb,
                     rng=np.random.default_rng(args.seed))
    s = res["a_score"]
    print(
        f"A {res['a_wins']:3d}  B {res['b_wins']:3d}  draw {res['draws']:3d}"
        f"   score {s:.3f}   ~{elo_text(s)} Elo"
    )


if __name__ == "__main__":
    main()
