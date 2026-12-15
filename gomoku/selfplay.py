"""Self-play game generation."""

from __future__ import annotations

import numpy as np

from .game import GameState
from .mcts import choose_move, policy_from_visits
from .replay import board_bytes


def aux_targets(state: GameState) -> np.ndarray:
    """(mover has a winning move now, opponent would win if the mover passed)."""
    me = state.to_move
    a = 1.0 if state.immediate_win(me) is not None else 0.0
    b = 1.0 if state.immediate_win(1 - me) is not None else 0.0
    return np.array([a, b], np.float32)


def play_game(
    mcts, cfg: dict, rng: np.random.Generator, sims: int | None = None, info: dict | None = None
) -> list[dict]:
    """Play one self-play game and return training records with outcomes filled in.

    If ``info`` is given, it receives a few summary fields (plies, resigned,
    winner, draw) that the training loop aggregates for the dashboard.
    """
    sp = cfg["selfplay"]
    use_aux = bool(cfg["net"].get("aux"))
    temp_moves = int(sp["temperature_moves"])
    sims = int(sims or sp["sims"])

    state = GameState()
    recs: list[dict] = []
    streak = [0, 0]
    resigned = 0

    while not state.is_terminal() and state.count < int(sp["max_game_moves"]):
        p = state.to_move
        visits = mcts.run(state, sims, add_noise=state.count < temp_moves)
        temp = 1.0 if state.count < temp_moves else float(sp["temperature_final"])
        mv = choose_move(visits, temp, rng)
        if mv < 0:
            break
        bm, bo = state.mover_bitboards()
        rec = {
            "board": board_bytes(bm, bo),
            "policy": policy_from_visits(visits, 1.0),
            "last": state.last if state.last >= 0 else 255,
            "black": p == 0,
        }
        if use_aux:
            rec["aux"] = aux_targets(state)
        recs.append(rec)

        q = float(mcts.root_value)
        streak[p] = streak[p] + 1 if q < float(sp["resign_threshold"]) else 0
        state.play(mv)
        if streak[p] >= int(sp["resign_plies"]) and rng.random() > float(sp["resign_check_prob"]):
            resigned = p + 1  # this player gives up; the opponent wins
            break

    if state.won:
        winner = state.won
    elif resigned:
        winner = 3 - resigned
    else:
        winner = 0
    for r in recs:
        if winner == 0:
            r["value"] = 0.0
        else:
            r["value"] = 1.0 if (winner == 1) == bool(r["black"]) else -1.0
    if info is not None:
        info.update(plies=len(recs), resigned=int(resigned != 0), winner=winner,
                    draw=int(winner == 0))
    return recs
