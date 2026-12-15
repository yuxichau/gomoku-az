"""Head-to-head matches, used for checkpoints' strength labels."""

from __future__ import annotations

import numpy as np

from .game import GameState


def play_match(
    a,
    b,
    games: int,
    sims_a: int = 0,
    sims_b: int = 0,
    max_moves: int = 225,
    rng: np.random.Generator | None = None,
) -> dict:
    """Alternate colours. Returns counts plus ``a_score`` in [0, 1]."""
    rng = rng or np.random.default_rng()
    a_wins = b_wins = draws = 0
    for g in range(games):
        state = GameState()
        a_black = g % 2 == 0
        while not state.is_terminal() and state.count < max_moves:
            black_to_move = state.to_move == 0
            if black_to_move == a_black:
                mv = a.choose(state, sims_a)
            else:
                mv = b.choose(state, sims_b)
            if mv < 0:
                break
            state.play(mv)
        w = state.won
        if w == 0:
            draws += 1
        elif (w == 1) == a_black:
            a_wins += 1
        else:
            b_wins += 1
    decided = a_wins + b_wins
    return {
        "games": games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_score": (a_wins + 0.5 * draws) / games if games else 0.0,
        "a_winrate_decided": a_wins / decided if decided else 0.0,
    }
