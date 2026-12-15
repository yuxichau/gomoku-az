"""Training dashboard: reads runs/*/metrics.jsonl and charts it.

    python -m gomoku.dashboard            # http://127.0.0.1:8770
    python -m gomoku.dashboard --run quick

The server is read-only. It works whether or not training is running, and it
recovers the full history after a restart, because every point is on disk.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .metrics import list_runs, read_metrics

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"


def collect(root: Path, run: str | None) -> dict:
    runs = list_runs(root)
    if run not in runs:
        # default to the run that was written most recently, i.e. the live one
        run = max(runs, key=lambda r: (root / "runs" / r / "metrics.jsonl").stat().st_mtime) if runs else None
    if run is None:
        return {"runs": [], "run": None, "metrics": [], "eval": [], "checkpoints": []}

    d = root / "runs" / run
    metrics = read_metrics(d / "metrics.jsonl")
    evals = read_metrics(d / "eval.jsonl")
    metric_by_it = {int(row["it"]): row for row in metrics if row.get("it") is not None}
    sorted_its = sorted(metric_by_it)
    ckpts = []
    for meta_path in sorted((d / "ckpt").glob("*/meta.json")):
        try:
            m = json.loads(meta_path.read_text())
        except Exception:
            continue
        if not (meta_path.parent / "model.pt").exists():
            continue
        iteration = int(m.get("iteration", 0))
        row = metric_by_it.get(iteration, {})
        accumulated = int(m.get("games_total", row.get("games", 0)) or 0)
        prior = max((i for i in sorted_its if i < iteration), default=None)
        prior_total = int(metric_by_it[prior].get("games", 0) or 0) if prior is not None else 0
        ckpts.append(
            {
                "name": meta_path.parent.name,
                "iteration": iteration,
                "games": max(0, accumulated - prior_total),
                "accumulated_games": accumulated,
                "policy_loss": row.get("policy"),
                "value_loss": row.get("value"),
                "winrate": row.get("winrate_greedy", m.get("winrate_greedy")),
                "params": m.get("params"),
                "created": m.get("created"),
                "path": str(meta_path.parent),
            }
        )
    ckpts.sort(key=lambda c: c["iteration"])
    hb = d / "heartbeat"
    hb_age, hb_data = None, {}
    if hb.exists():
        hb_age = time.time() - hb.stat().st_mtime
        try:
            parsed = json.loads(hb.read_text())
            hb_data = parsed if isinstance(parsed, dict) else {"t": float(parsed)}
        except Exception:
            hb_data = {"t": hb.stat().st_mtime}
    alive = hb_age is not None and hb_age < 20
    return {
        "alive": alive,
        "heartbeat_age": hb_age,
        "current_it": hb_data.get("it"),
        "pass_start": hb_data.get("pass_start"),
        "runs": runs,
        "run": run,
        "metrics": metrics,
        "eval": evals,
        "checkpoints": ckpts,
        "server_time": time.time(),
    }


def make_handler(root: Path):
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

        def do_GET(self) -> None:
            u = urlparse(self.path)
            if u.path in ("/", "/dashboard"):
                self._send(200, (WEB / "dashboard.html").read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/series":
                q = parse_qs(u.query)
                run = (q.get("run") or [None])[0]
                body = json.dumps(collect(root, run)).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Training dashboard")
    ap.add_argument("--run", default=None)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    root = Path.cwd()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(root))
    url = f"http://{args.host}:{args.port}/"
    runs = list_runs(root)
    print(f"dashboard at {url}  (runs: {', '.join(runs) if runs else 'none yet'})")
    if not args.no_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
