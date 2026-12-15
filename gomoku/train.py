"""Training driver.

Loop shape:

    self-play (N games) -> replay buffer -> K optimiser steps -> eval -> checkpoint

Every checkpoint is a self-contained directory with ``model.pt`` and
``meta.json``, so the play UI can load any of them without knowing the config.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .arena import play_match
from .config import load_config, read_json, save_json
from .metrics import MetricsLog
from .mcts import MCTS, NetEvaluator
from .network import build_net, load_checkpoint, pick_device, save_checkpoint
from .opponents import GreedyAgent, NetAgent
from .replay import ReplayBuffer, planes_batch
from .selfplay import play_game

_W: dict = {}


# ---------------------------------------------------------------- workers
def _init_worker(ckpt: str, cfg: dict, device: str, seed: int) -> None:
    net, _, _ = load_checkpoint(ckpt, device)
    net.eval()
    _W.update(
        mcts=MCTS(NetEvaluator(net, device, cfg["selfplay"]["tta"]), cfg),
        cfg=cfg,
        device=device,
        rng=np.random.default_rng(seed),
        ckpt=ckpt,
    )


def _play_one(job):
    ckpt, seed = job
    if _W["ckpt"] != ckpt:  # weights changed between iterations
        net, _, _ = load_checkpoint(ckpt, _W["device"])
        net.eval()
        _W["mcts"] = MCTS(NetEvaluator(net, _W["device"], _W["cfg"]["selfplay"]["tta"]), _W["cfg"])
        _W["ckpt"] = ckpt
    _W["rng"] = np.random.default_rng(seed)
    info: dict = {}
    recs = play_game(_W["mcts"], _W["cfg"], _W["rng"], info=info)
    return recs, info


# ---------------------------------------------------------------- helpers
def eval_vs_greedy(net, cfg: dict, device, games: int, sims: int, seed: int = 0) -> dict:
    net.eval()
    mcts = MCTS(NetEvaluator(net, device, cfg["selfplay"]["tta"]), cfg)
    a = NetAgent(mcts, "net")
    b = GreedyAgent(noise=0.05, rng=np.random.default_rng(seed))
    res = play_match(a, b, games, sims_a=sims, sims_b=0, rng=np.random.default_rng(seed + 1))
    net.train()
    return res


def probe_metrics(net, buf: ReplayBuffer, device, n: int = 256):
    """Two cheap health metrics: policy entropy and mean |value|.

    Entropy collapsing toward 0 is the early-warning sign of a policy that has
    over-committed to a handful of openings.
    """
    if len(buf) < n:
        return None, None
    was_training = net.training
    net.eval()
    s = buf.sample(n, np.random.default_rng(12345))
    x = torch.from_numpy(planes_batch(s[0], s[3], s[4])).to(device)
    with torch.no_grad():
        logits, v, _ = net(x)
        p = torch.softmax(logits, 1)
        ent = float(-(p * torch.log(p + 1e-9)).sum(1).mean())
        vabs = float(v.abs().mean())
    if was_training:
        net.train()
    return ent, vabs


def snapshot(net, cfg: dict, run_dir: Path, it: int, extra: dict, name: str | None = None) -> Path:
    d = run_dir / "ckpt" / (name or f"gen_{it:04d}")
    meta = {
        "iteration": it,
        "run": cfg["run"]["name"],
        "net_cfg": cfg["net"],
        "params": net.n_params(),
        "selfplay_sims": cfg["selfplay"]["sims"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    save_checkpoint(d, net, cfg["net"], meta)
    save_json({"iteration": it, "checkpoint": str(d)}, run_dir / "latest.json")
    return d


def train_steps(net, opt, buf: ReplayBuffer, cfg: dict, device, rng, steps: int) -> dict:
    tr = cfg["train"]
    net.train()
    tot = tp = tv = 0.0
    for _ in range(steps):
        s = buf.sample(tr["batch_size"], rng, tr["recent_bias"])
        boards, pols, vals, lasts, blacks = s[:5]
        x = torch.from_numpy(planes_batch(boards, lasts, blacks)).to(device)
        pt = torch.from_numpy(pols).to(device)
        vt = torch.from_numpy(vals).to(device)
        logits, v, aux = net(x)
        loss_p = -(pt * torch.log_softmax(logits, dim=1)).sum(1).mean()
        loss_v = F.mse_loss(v, vt)
        loss = tr["policy_weight"] * loss_p + tr["value_weight"] * loss_v
        if aux is not None and len(s) > 5:
            at = torch.from_numpy(s[5]).to(device)
            loss = loss + tr["aux_weight"] * F.binary_cross_entropy_with_logits(aux, at)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        tot += float(loss.detach())
        tp += float(loss_p.detach())
        tv += float(loss_v.detach())
    return {"loss": tot / steps, "policy": tp / steps, "value": tv / steps}


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train a gomoku AlphaZero net")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--name", default=None, help="run name (defaults to config)")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--games", type=int, default=None, help="games per iteration")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true", help="resume from runs/<name>/latest.json")
    ap.add_argument("--fresh", action="store_true", help="overwrite an existing run")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.name:
        cfg["run"]["name"] = args.name
    if args.iterations is not None:
        cfg["run"]["iterations"] = args.iterations
    if args.games is not None:
        cfg["run"]["games_per_iter"] = args.games
    if args.workers is not None:
        cfg["selfplay"]["workers"] = args.workers

    device = pick_device(args.device)
    run_dir = Path("runs") / cfg["run"]["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh and (run_dir / "latest.json").exists():
        import shutil

        shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)

    save_json(cfg, run_dir / "config.json")

    rng = np.random.default_rng(cfg["run"]["seed"] + 12345)
    torch.manual_seed(cfg["run"]["seed"])

    start_it = 0
    games_total = 0
    positions_total = 0
    last_score = None
    buf = ReplayBuffer(cfg["train"]["buffer_positions"], aux=bool(cfg["net"].get("aux")))

    latest = run_dir / "latest.json"
    if args.resume and latest.exists():
        info = read_json(latest)
        ckpt = Path(info["checkpoint"])
        net, _, meta = load_checkpoint(ckpt, device)
        net.train()
        cfg["net"] = meta.get("net_cfg", cfg["net"])
        start_it = int(meta.get("iteration", 0)) + 1
        games_total = int(meta.get("games_total", 0))
        positions_total = int(meta.get("positions_total", 0))
        last_score = meta.get("winrate_greedy")
        bp = run_dir / "buffer.npz"
        if bp.exists():
            buf.load(bp)
        print(f"resumed at iteration {start_it} ({len(buf)} positions buffered) from {ckpt}")
    else:
        net = build_net(cfg["net"]).to(device)
        net.train()
        if not (run_dir / "ckpt").exists() or args.fresh:
            snapshot(net, cfg, run_dir, -1, {"games_total": 0, "positions_total": 0,
                                             "winrate_greedy": None, "note": "untrained"},
                     name="init")
            print(f"wrote initial checkpoint {run_dir}/ckpt/init (random weights)")

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    steps = int(cfg["train"]["steps_per_iter"])
    target_min = float(cfg["run"].get("minutes_per_iter") or 0.0)
    # first guess keyed to search depth (measured: ~2.0 s/game at 300 sims
    # on an M4 Pro). Deliberately pessimistic: a short first pass is better
    # than an overrun. Replaced by the real measurement after pass one.
    sec_per_game = max(0.6, 2.0 * int(cfg["selfplay"]["sims"]) / 300.0)
    measured = 0
    prev_games = 0
    other_dt = 0.0          # training + eval + checkpoint time, from last pass
    workers = max(1, int(cfg["selfplay"]["workers"]))
    pool = None
    if workers > 1:
        import multiprocessing as mp

        tmp_ckpt = run_dir / "_worker_ckpt"
        save_checkpoint(tmp_ckpt, net, cfg["net"], {"iteration": start_it})
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(workers, initializer=_init_worker,
                        initargs=(str(tmp_ckpt), cfg, str(device), cfg["run"]["seed"]))
        print(f"self-play pool: {workers} workers")

    total_iters = int(cfg["run"]["iterations"])
    t_start = time.time()
    log = MetricsLog(run_dir / "metrics.jsonl")
    it = start_it - 1

    hb_path = run_dir / "heartbeat"
    hb_stop = threading.Event()
    hb_state = {"t": time.time(), "it": start_it - 1, "pass_start": time.time()}

    def _beat() -> None:
        while not hb_stop.wait(5.0):
            hb_state["t"] = time.time()
            try:
                hb_path.write_text(json.dumps(hb_state))
            except OSError:
                pass

    threading.Thread(target=_beat, daemon=True).start()
    try:
        for it in range(start_it, total_iters):
            t0 = time.time()
            hb_state["it"] = it
            hb_state["pass_start"] = t0
            lr = cfg["train"]["lr"] * (cfg["train"]["lr_decay"] ** (it // max(1, cfg["train"]["lr_decay_every"])))
            for g in opt.param_groups:
                g["lr"] = lr

            games = int(cfg["run"]["games_per_iter"])
            if target_min > 0:
                # trim the game count so a pass lands near the time budget
                # pass one has no measurement of the non-self-play work, so reserve a guess
                budget = target_min * 60.0 - max(other_dt, 25.0) - 5.0
                games = int(max(4, min(games, budget / max(sec_per_game, 0.2))))
                if prev_games:  # damp the estimate so the pace does not oscillate
                    games = int(min(max(games, 0.8 * prev_games), 1.2 * prev_games))
            prev_games = games
            if pool is not None:
                save_checkpoint(run_dir / "_worker_ckpt", net, cfg["net"], {"iteration": it})
                jobs = [(str(run_dir / "_worker_ckpt"), int(rng.integers(1 << 30))) for _ in range(games)]
                out = list(pool.imap_unordered(_play_one, jobs, chunksize=1))
                batch = [r for r, _ in out]
                infos = [i for _, i in out]
            else:
                mcts = MCTS(NetEvaluator(net, device, cfg["selfplay"]["tta"]), cfg)
                net.eval()
                batch, infos = [], []
                for _ in range(games):
                    info: dict = {}
                    batch.append(play_game(mcts, cfg, rng, info=info))
                    infos.append(info)
                net.train()

            dt_sp = time.time() - t0
            if games:
                m = dt_sp / games
                sec_per_game = m if measured == 0 else 0.6 * sec_per_game + 0.4 * m
                measured += 1
            npos = sum(len(r) for r in batch)
            for recs in batch:
                buf.add(recs, it)
            games_total += games
            positions_total += npos

            stats = {}
            if len(buf) >= int(cfg["train"]["min_positions"]):
                # never run more than one pass over the buffer while it is small
                steps_this = min(steps, max(1, len(buf) // int(cfg["train"]["batch_size"])))
                stats = train_steps(net, opt, buf, cfg, device, rng, steps_this)

            score = None
            if it % int(cfg["run"]["eval_every"]) == 0:
                res = eval_vs_greedy(net, cfg, device, int(cfg["run"]["eval_games"]),
                                     int(cfg["run"]["eval_sims"]), seed=it)
                score = res["a_score"]
                last_score = score
                with open(run_dir / "eval.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"iteration": it, **res}) + "\n")

            if it % int(cfg["run"]["checkpoint_every"]) == 0 or it == total_iters - 1:
                snapshot(net, cfg, run_dir, it, {
                    "games_total": games_total,
                    "positions_total": positions_total,
                    "winrate_greedy": last_score,
                })
                if cfg["run"]["save_buffer"]:
                    buf.save(run_dir / "buffer.npz")

            dt = time.time() - t0
            measured_other = max(0.0, dt - dt_sp)
            other_dt = measured_other if it == start_it else 0.5 * other_dt + 0.5 * measured_other
            gps = games / max(dt, 1e-9) * 3600.0
            ent, vabs = probe_metrics(net, buf, device)
            log.append({
                "it": it,
                "games": games_total,
                "positions": positions_total,
                "buffer": len(buf),
                "loss": round(stats.get("loss", float("nan")), 4),
                "policy": round(stats.get("policy", float("nan")), 4),
                "value": round(stats.get("value", float("nan")), 4),
                "lr": lr,
                "games_per_hour": round(gps, 1),
                "sims_per_s": round(cfg["selfplay"]["sims"] * npos / max(dt, 1e-9), 0),
                "winrate_greedy": last_score,
                "avg_plies": round(npos / max(games, 1), 1),
                "resign_frac": round(float(np.mean([i.get("resigned", 0) for i in infos])), 3),
                "draw_frac": round(float(np.mean([i.get("draw", 0) for i in infos])), 3),
                "policy_entropy": None if ent is None else round(ent, 4),
                "value_absmean": None if vabs is None else round(vabs, 4),
                "elapsed_h": round((time.time() - t_start) / 3600.0, 3),
            })
            print(
                f"it {it:4d} | {games} games {dt:6.1f}s ({gps:5.1f}/h) | "
                f"buf {len(buf):7d} | loss {stats.get('loss', float('nan')):.3f}"
                f" p {stats.get('policy', float('nan')):.3f} v {stats.get('value', float('nan')):.3f}"
                f" | vs greedy {last_score if last_score is not None else float('nan'):.2f}"
                f" | lr {lr:.1e} | {dt / 60:.1f} min",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\ninterrupted - saving current weights so the run is not lost")
        snapshot(net, cfg, run_dir, it, {"games_total": games_total,
                                          "positions_total": positions_total,
                                          "winrate_greedy": last_score,
                                          "note": "interrupted"},
                 name=f"gen_{max(it, 0):04d}_interrupted")
        raise
    finally:
        hb_stop.set()
        if pool is not None:
            pool.terminate()

    print(f"done in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
