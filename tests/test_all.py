"""Framework tests. Run with: python tests/test_all.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gomoku.config import load_config
from gomoku.game import (
    BOARD,
    N,
    SYMS,
    GameState,
    has_five,
    move_of,
    planes_from,
)
from gomoku.mcts import MCTS, NetEvaluator
from gomoku.network import build_net, load_checkpoint, save_checkpoint
from gomoku.replay import ReplayBuffer, board_bytes, planes_batch
from gomoku.selfplay import play_game


def fresh() -> dict:
    cfg = load_config()
    cfg["mcts"]["capacity_sims"] = 512
    cfg["mcts"]["batch"] = 16
    return cfg


def make_net(cfg: dict):
    return build_net({"blocks": 2, "channels": 16, "dilations": [1, 2]})


class UniformEval:
    """Uniform prior and value 0: isolates the search from the network."""

    def evaluate(self, planes: np.ndarray):
        b = planes.shape[0]
        return np.zeros((b, N), np.float32), np.zeros(b, np.float32)


class OracleEval:
    """Uniform priors; value = +1/-1 when a side has a move that wins at once.

    Enough signal to distinguish "blocks the four" from "does not", and it
    exercises the sign convention of the leaf value.
    """

    def evaluate(self, planes: np.ndarray):
        b = planes.shape[0]
        vals = np.zeros(b, np.float32)
        for k in range(b):
            mine = 0
            theirs = 0
            for i in np.flatnonzero(planes[k, 0]):
                mine |= 1 << int(i)
            for i in np.flatnonzero(planes[k, 1]):
                theirs |= 1 << int(i)
            if _has_immediate_win(mine, theirs):
                vals[k] = 1.0
            elif _has_immediate_win(theirs, mine):
                vals[k] = -1.0
        return np.zeros((b, N), np.float32), vals


def _has_immediate_win(me: int, opp: int) -> bool:
    occupied = me | opp
    for i in range(N):
        if (occupied >> i) & 1:
            continue
        if has_five(me | (1 << i), i):
            return True
    return False


def test_win_detection() -> None:
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        g = GameState()
        r0, c0 = (3, 2) if dc >= 0 else (3, 10)
        cells = [(r0 + dr * k, c0 + dc * k) for k in range(5)]
        bb = 0
        for r, c in cells:
            bb |= 1 << move_of(r, c)
        assert has_five(bb, move_of(*cells[0]))
        assert has_five(bb, move_of(*cells[4]))
        assert not has_five(bb & ~(1 << move_of(*cells[0])), move_of(*cells[1]))


def test_overline_wins() -> None:
    bb = 0
    cells = [(7, c) for c in range(2, 8)]  # six in a row
    for r, c in cells:
        bb |= 1 << move_of(r, c)
    assert has_five(bb, move_of(7, 4))


def test_no_false_positive_gap() -> None:
    bb = 0
    for c in (2, 3, 5, 6, 7):
        bb |= 1 << move_of(7, c)
    assert not has_five(bb, move_of(7, 3))


def test_play_undo() -> None:
    g = GameState()
    before = (list(g.bb), g.to_move, g.last, g.count)
    g.play(move_of(7, 7))
    assert g.count == 1 and g.to_move == 1 and g.last == move_of(7, 7)
    assert not (g.legal_mask() >> move_of(7, 7)) & 1
    g.undo()
    assert (list(g.bb), g.to_move, g.last, g.count) == before


def test_legal_mask() -> None:
    g = GameState()
    assert g.legal_mask() == (1 << N) - 1
    g.play(0)
    assert g.legal_mask() == ((1 << N) - 1) & ~1


def test_perspective_planes() -> None:
    g = GameState()
    g.play(move_of(7, 7))  # black centre
    p = g.planes()
    assert p.shape == (4, BOARD, BOARD)
    idx = move_of(7, 7)
    # white to move: its own stones are empty, the black stone is the opponent's
    assert p[0].reshape(-1)[idx] == 0
    assert p[1].reshape(-1)[idx] == 1
    assert p[2].reshape(-1)[idx] == 1  # last move marker
    assert p[3].mean() == 0  # white is not black


def test_planes_consistency() -> None:
    """Training planes and inference planes must agree bit for bit."""
    g = GameState()
    for r, c in [(7, 7), (7, 8), (6, 6), (8, 8), (5, 5)]:
        g.play(move_of(r, c))
    bm, bo = g.mover_bitboards()
    inc = g.planes()
    bb = board_bytes(bm, bo)
    tr = planes_batch(bb[None], np.array([g.last]), np.array([1 if g.to_move == 0 else 0]))[0]
    assert np.array_equal(inc, tr), (inc.sum(), tr.sum())


def test_symmetries() -> None:
    assert len(SYMS) == 8
    assert len({tuple(p) for p in SYMS}) == 8
    g = GameState()
    for r, c in [(7, 7), (7, 8), (6, 6), (8, 8), (5, 5)]:
        g.play(move_of(r, c))
    bb = g.bb[0]
    for k in range(8):
        perm = SYMS[k]
        inv = np.argsort(perm)
        # a stone at i moves to perm[i]
        moved = 0
        for i in range(N):
            if (bb >> i) & 1:
                moved |= 1 << int(perm[i])
        back = 0
        for i in range(N):
            if (moved >> i) & 1:
                back |= 1 << int(inv[i])
        assert back == bb


def test_mcts_finds_forced_win() -> None:
    cfg = fresh()
    net = make_net(cfg)
    mcts = MCTS(NetEvaluator(net, torch.device("cpu")), cfg)
    g = GameState()
    seq = [(7, 3), (0, 0), (7, 4), (2, 2), (7, 5), (4, 4), (7, 6), (6, 6)]
    for r, c in seq:
        g.play(move_of(r, c))
    assert g.to_move == 0
    visits = mcts.run(g, 200)
    best = int(np.argmax(visits))
    assert best in {move_of(7, 2), move_of(7, 7)}, (best, visits.sum())
    assert set(mcts.proven_moves()) & {move_of(7, 2), move_of(7, 7)}


def test_mcts_visits_are_legal() -> None:
    cfg = fresh()
    net = make_net(cfg)
    mcts = MCTS(NetEvaluator(net, torch.device("cpu")), cfg)
    g = GameState()
    g.play(move_of(7, 7))
    visits = mcts.run(g, 64)
    legal = g.legal_mask()
    for i in range(N):
        if visits[i] > 0:
            assert (legal >> i) & 1
    assert visits.sum() > 0


def test_mcts_blocks_immediate_loss() -> None:
    """White must answer a single-ended black four, or black wins next move."""
    cfg = fresh()
    cfg["mcts"]["capacity_sims"] = 2000
    mcts = MCTS(OracleEval(), cfg)
    g = GameState()
    for r, c in [(7, 0), (0, 0), (7, 1), (2, 2), (7, 2), (4, 4), (7, 3)]:
        g.play(move_of(r, c))
    assert g.to_move == 1
    visits = mcts.run(g, 300)
    best = int(np.argmax(visits))
    assert best == move_of(7, 4), (best, int(visits.sum()))


def test_buffer_roundtrip() -> None:
    buf = ReplayBuffer(1000)
    recs = [
        {"board": np.zeros(N, np.uint8), "policy": np.full(N, 1 / N, np.float32),
         "value": 1.0, "last": 255, "black": True},
        {"board": np.ones(N, np.uint8), "policy": np.zeros(N, np.float32),
         "value": -1.0, "last": 12, "black": False},
    ]
    buf.add(recs, iteration=3)
    assert len(buf) == 2
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "b.npz"
        buf.save(p)
        b2 = ReplayBuffer(1000)
        b2.load(p)
        assert len(b2) == 2
        assert np.allclose(b2.value[:2], buf.value[:2])
        assert np.array_equal(b2.board[:2], buf.board[:2])


def test_net_save_load() -> None:
    cfg = fresh()
    net = make_net(cfg)
    x = torch.randn(2, 4, BOARD, BOARD)
    net.eval()
    with torch.no_grad():
        p0, v0, _ = net(x)
    with tempfile.TemporaryDirectory() as d:
        save_checkpoint(d, net, {"blocks": 2, "channels": 16, "dilations": [1, 2]},
                        {"iteration": 7, "run": "t"})
        net2, net_cfg, meta = load_checkpoint(d, "cpu")
        assert net_cfg["channels"] == 16
        assert meta["iteration"] == 7
        with torch.no_grad():
            p1, v1, _ = net2(x)
        assert torch.allclose(p0, p1, atol=1e-6)
        assert torch.allclose(v0, v1, atol=1e-6)


def test_selfplay_game() -> None:
    cfg = fresh()
    cfg["selfplay"]["sims"] = 12
    cfg["selfplay"]["temperature_moves"] = 4
    cfg["selfplay"]["resign_check_prob"] = 1.0
    net = make_net(cfg)
    mcts = MCTS(NetEvaluator(net, torch.device("cpu")), cfg)
    recs = play_game(mcts, cfg, np.random.default_rng(0))
    assert recs, "self-play produced no positions"
    for r in recs:
        assert r["policy"].shape == (N,)
        assert abs(r["value"]) <= 1.0
        assert abs(float(r["policy"].sum()) - 1.0) < 1e-3
    # every position must be labelled for its own mover
    assert any(r["value"] == 1.0 for r in recs)


def test_planes_batch_masks() -> None:
    boards = np.zeros((2, N), np.uint8)
    boards[0, 5] = 1
    boards[0, 6] = 2
    x = planes_batch(boards, np.array([6, 255]), np.array([1, 0]))
    assert x.shape == (2, 4, BOARD, BOARD)
    assert x[0, 0].reshape(-1)[5] == 1 and x[0, 1].reshape(-1)[6] == 1
    assert x[0, 2].reshape(-1)[6] == 1
    assert x[1, 2].sum() == 0  # 255 means "no last move"
    assert x[1, 3].sum() == 0


def test_resignation_labels() -> None:
    """A player who resigns must be labelled the loser, not the winner."""
    cfg = fresh()
    cfg["selfplay"].update(
        sims=1, temperature_moves=0, temperature_final=0.0,
        resign_threshold=-0.5, resign_plies=1, resign_check_prob=0.0,
        max_game_moves=20,
    )

    class LosingMCTS:
        root_value = -1.0

        def run(self, state, sims, add_noise=False):
            v = np.zeros(N, np.float32)
            v[state.legal_moves()[0]] = 1.0
            return v

    recs = play_game(LosingMCTS(), cfg, np.random.default_rng(0))
    assert recs, "no records"
    # Black moves first, sees a lost position, and resigns: Black loses.
    assert recs[0]["black"] is True
    assert recs[0]["value"] == -1.0, recs[0]["value"]


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]


def main() -> int:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"  ok  {t.__name__}")
        except Exception as e:
            failed += 1
            import traceback

            print(f" FAIL {t.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
