"""Local web UI: play against any checkpoint, with visit-count visualisation.

    python -m gomoku.play --checkpoint runs/main/ckpt/gen_0040
    python -m gomoku.play --latest

The server keeps one cached model per checkpoint path, so switching between
generations is instant after the first load.
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .config import load_config, read_json
from .game import BOARD, N, GameState, move_name
from .mcts import MCTS, NetEvaluator, choose_move
from .network import load_checkpoint, pick_device
from .opponents import GreedyAgent

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# ---------------------------------------------------------------- state
class Session:
    def __init__(self, cfg: dict, device) -> None:
        self.cfg = cfg
        self.device = device
        self.lock = threading.Lock()
        self._models: dict[str, tuple] = {}
        self.state = GameState()
        self.ckpt: str | None = None
        self.opponent_spec: str | None = None
        self.sims = int(cfg["play"]["sims"])
        self.human_black = True
        self.mode = "human"
        self.agent_black: str = "greedy"
        self.agent_white: str = "greedy"
        self.agent_stats: dict = {}
        self.message = "Pick a checkpoint and start a game."

    # ---- models -----------------------------------------------------
    def _model(self, ckpt_path: str) -> MCTS:
        if ckpt_path in self._models:
            return self._models[ckpt_path][1]
        net, net_cfg, meta = load_checkpoint(ckpt_path, self.device)
        net.eval()
        cfg = copy.deepcopy(self.cfg)
        cfg["mcts"]["capacity_sims"] = max(2048, self.sims)
        cfg["net"] = net_cfg
        mcts = MCTS(NetEvaluator(net, self.device, cfg["selfplay"]["tta"]), cfg)
        self._models[ckpt_path] = (meta, mcts)
        return mcts

    def set_checkpoint(self, ckpt_path: str) -> None:
        # normalise: the UI compares this against absolute paths from the list
        p = str(Path(ckpt_path).resolve())
        self._model(p)
        self.ckpt = p
        self.opponent_spec = p

    def set_agent(self, spec: str) -> str:
        if spec == "greedy":
            return spec
        p = str(Path(spec).resolve())
        if not (Path(p) / "model.pt").exists():
            raise FileNotFoundError(f"checkpoint not found: {spec}")
        self._model(p)
        return p

    def agent_label(self, spec: str | None) -> str:
        if not spec:
            return "Agent"
        if spec == "greedy":
            return "Greedy"
        meta = self._models.get(spec, ({}, None))[0]
        run = meta.get("run", "checkpoint")
        iteration = int(meta.get("iteration", 0))
        return f"{run} · {'init' if iteration < 0 else f'gen {iteration:04d}'}"

    # ---- game -------------------------------------------------------
    def new_game(
        self,
        human_black: bool | None = None,
        mode: str | None = None,
        opponent_agent: str | None = None,
        agent_black: str | None = None,
        agent_white: str | None = None,
    ) -> None:
        if human_black is not None:
            self.human_black = bool(human_black)
        if mode in ("human", "selfplay"):
            self.mode = mode
        if opponent_agent:
            self.opponent_spec = self.set_agent(opponent_agent)
            if self.opponent_spec != "greedy":
                self.ckpt = self.opponent_spec
        if agent_black:
            self.agent_black = self.set_agent(agent_black)
        if agent_white:
            self.agent_white = self.set_agent(agent_white)
        if self.mode == "human" and self.ckpt:
            # In human mode the selected checkpoint is the opponent on either colour.
            self.agent_black = self.ckpt
            self.agent_white = self.ckpt
        self.state = GameState()
        self.agent_stats = {}
        self.message = "Your move." if self.mode == "human" and self.human_black else "Agent opens."
        if self.mode == "human" and not self.human_black:
            self._agent_move()

    def _agent_move(self) -> None:
        if self.state.is_terminal():
            return
        player = self.state.to_move
        if self.mode == "human":
            spec = self.opponent_spec or self.ckpt
        else:
            spec = self.agent_black if player == 0 else self.agent_white
        if not spec:
            return
        if spec == "greedy":
            mv = GreedyAgent(noise=0.0).choose(self.state)
            visits = np.zeros(N, np.float32)
            if mv >= 0:
                visits[mv] = 1.0
            stats = {
                "move": int(mv), "visits": visits.astype(int).tolist(),
                "q": [0.0] * N, "prior": [0.0] * N, "value": None,
                "proven": [], "name": "Greedy",
            }
        else:
            mcts = self._model(spec)
            visits = mcts.run(self.state, self.sims)
            mv = choose_move(visits, 0.0, np.random.default_rng())
            stats = {
                "move": int(mv),
                "visits": visits.astype(int).tolist(),
                "q": [round(float(x), 3) for x in mcts.q_values().tolist()],
                "prior": [round(float(x), 4) for x in mcts.priors().tolist()],
                "value": round(float(mcts.root_value), 3),
                "proven": mcts.proven_moves(),
                "name": self.agent_label(spec),
            }
        if mv < 0:
            return
        self.agent_stats = stats
        self.state.play(mv)

    def step(self) -> str | None:
        if self.mode != "selfplay":
            return "agent-vs-agent mode is not active"
        if self.state.is_terminal():
            return "game over"
        self._agent_move()
        return None

    def human_move(self, move: int) -> str | None:
        if self.mode != "human":
            return "human moves are disabled in agent-vs-agent mode"
        if self.state.is_terminal():
            return "game over"
        if not (0 <= move < N) or not (self.state.legal_mask() >> move) & 1:
            return "illegal move"
        if (self.state.to_move == 0) != self.human_black:
            return "not your turn"
        self.state.play(move)
        if not self.state.is_terminal():
            self._agent_move()
        return None

    def undo(self) -> None:
        if self.mode != "human":
            return
        # remove moves until it is the human's turn again
        for _ in range(2):
            if self.state.history:
                self.state.undo()
        if self.state.history and (self.state.to_move == 0) != self.human_black:
            self.state.undo()
        self.agent_stats = {}
        if (self.state.to_move == 0) != self.human_black:
            self._agent_move()

    # ---- serialisation ---------------------------------------------
    def snapshot(self) -> dict:
        st = self.state
        cells = st.cells().tolist()
        w = st.won
        if w == 1:
            msg = f"Black ({self.agent_label(self.agent_black)}) wins." if self.mode == "selfplay" else ("Black wins." if self.human_black else "Agent (Black) wins.")
        elif w == 2:
            msg = f"White ({self.agent_label(self.agent_white)}) wins." if self.mode == "selfplay" else ("Agent (White) wins." if self.human_black else "White wins.")
        elif st.is_full():
            msg = "Draw."
        elif self.mode == "selfplay":
            side = "Black" if st.to_move == 0 else "White"
            spec = self.agent_black if st.to_move == 0 else self.agent_white
            msg = f"{side} to move · {self.agent_label(spec)}"
        elif (st.to_move == 0) == self.human_black:
            msg = "Your move."
        else:
            msg = "Agent's turn."
        return {
            "cells": cells,
            "to_move": st.to_move,
            "winner": w,
            "full": st.is_full(),
            "last": st.last,
            "human_black": self.human_black,
            "mode": self.mode,
            "ckpt": self.ckpt,
            "opponent_agent": self.opponent_spec or self.ckpt,
            "agent_black": self.agent_black,
            "agent_white": self.agent_white,
            "black_label": self.agent_label(self.agent_black if self.mode == "selfplay" else (self.opponent_spec or self.ckpt)),
            "white_label": self.agent_label(self.agent_white if self.mode == "selfplay" else (self.opponent_spec or self.ckpt)),
            "sims": self.sims,
            "message": msg,
            "moves": [
                {"move": m, "player": p, "name": move_name(m)}
                for m, p in st.history
            ],
            "agent": self.agent_stats,
        }


def list_checkpoints(root: Path) -> list[dict]:
    out = []
    for meta_path in sorted(root.glob("runs/*/ckpt/*/meta.json")):
        try:
            meta = read_json(meta_path)
        except Exception:
            continue
        if not (meta_path.parent / "model.pt").exists():
            continue
        it = int(meta.get("iteration", 0))
        label = "random init" if it < 0 else f"gen {it:04d}"
        out.append(
            {
                "path": str(meta_path.parent),
                "run": meta.get("run", meta_path.parts[-3]),
                "iteration": it,
                "label": f"{meta.get('run', '?')} · {label}",
                "games": meta.get("games_total", 0),
                "positions": meta.get("positions_total", 0),
                "winrate_greedy": meta.get("winrate_greedy"),
                "params": meta.get("params"),
                "created": meta.get("created"),
            }
        )
    out.sort(key=lambda d: d.get("created") or "")  # newest last, across runs
    return out


# ---------------------------------------------------------------- server
def make_handler(session: Session, root: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0) or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n).decode())
            except Exception:
                return {}

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                data = (WEB / "index.html").read_bytes()
                self._send(200, data, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                with session.lock:
                    self._json(session.snapshot())
            elif self.path == "/api/checkpoints":
                self._json({"checkpoints": list_checkpoints(root)})
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            body = self._body()
            with session.lock:
                try:
                    if self.path == "/api/new":
                        ck = body.get("ckpt")
                        mode = body.get("mode", "human")
                        if ck and mode == "human":
                            session.set_checkpoint(ck)
                        session.sims = int(body.get("sims", session.sims))
                        session.new_game(
                            body.get("human_black", session.human_black),
                            mode=mode,
                            opponent_agent=body.get("opponent_agent"),
                            agent_black=body.get("agent_black"),
                            agent_white=body.get("agent_white"),
                        )
                        self._json(session.snapshot())
                    elif self.path == "/api/move":
                        err = session.human_move(int(body.get("move", -1)))
                        snap = session.snapshot()
                        if err:
                            snap["error"] = err
                        self._json(snap)
                    elif self.path == "/api/step":
                        err = session.step()
                        snap = session.snapshot()
                        if err:
                            snap["error"] = err
                        self._json(snap)
                    elif self.path == "/api/undo":
                        session.undo()
                        self._json(session.snapshot())
                    elif self.path == "/api/sims":
                        session.sims = int(body.get("sims", session.sims))
                        self._json(session.snapshot())
                    else:
                        self._send(404, b"not found", "text/plain")
                except Exception as exc:
                    self._json({"error": str(exc)}, 400)

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Play against a gomoku checkpoint")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    root = Path.cwd()
    if args.list:
        for c in list_checkpoints(root):
            wr = c["winrate_greedy"]
            wr = f"{wr:.2f} vs greedy" if wr is not None else "unevaluated"
            print(f"{c['label']:28s} {c['games']:7d} games  {wr}  {c['path']}")
        return

    cfg = load_config(args.config)
    if args.sims:
        cfg["play"]["sims"] = args.sims
    if args.port:
        cfg["play"]["port"] = args.port
    if args.host:
        cfg["play"]["host"] = args.host

    device = pick_device()
    session = Session(cfg, device)

    ckpt = args.checkpoint
    if ckpt is None:
        latest = Path("runs") / cfg["run"]["name"] / "latest.json"
        if args.latest and latest.exists():
            ckpt = read_json(latest)["checkpoint"]
        else:
            found = list_checkpoints(root)
            if found:
                ckpt = found[-1]["path"]
    if ckpt:
        session.set_checkpoint(ckpt)
        session.new_game(True)
        print(f"loaded {ckpt}")
    else:
        print("no checkpoint found; start a training run or pass --checkpoint")

    srv = ThreadingHTTPServer((cfg["play"]["host"], int(cfg["play"]["port"])), make_handler(session, root))
    url = f"http://{cfg['play']['host']}:{cfg['play']['port']}/"
    print(f"playing at {url}  (ctrl-c to stop)")
    if not args.no_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
