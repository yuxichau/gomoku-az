"""Baseline opponents: random and a 1-ply pattern greedy. Used for sanity checks."""

from __future__ import annotations

import numpy as np

from .game import BOARD, N, GameState, bit_indices, has_five


class RandomAgent:
    name = "random"

    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng or np.random.default_rng()

    def choose(self, state: GameState, sims: int = 0, temperature: float = 0.0) -> int:
        moves = state.legal_moves()
        return int(self.rng.choice(moves))


class GreedyAgent:
    """Win if possible, block a loss, otherwise maximise a local line score."""

    name = "greedy"

    def __init__(self, noise: float = 0.0, rng: np.random.Generator | None = None) -> None:
        self.noise = noise
        self.rng = rng or np.random.default_rng()

    def choose(self, state: GameState, sims: int = 0, temperature: float = 0.0) -> int:
        me = state.to_move
        my_bb = state.bb[me]
        opp_bb = state.bb[1 - me]
        legal = bit_indices(state.legal_mask())
        if not legal:
            return -1

        win = state.immediate_win(me)
        if win is not None:
            return win
        block = state.immediate_win(1 - me)
        if block is not None:
            return block

        best, best_moves = -1e9, []
        for mv in legal:
            score = self._score(my_bb | (1 << mv), opp_bb | (1 << mv), mv)
            if score > best:
                best, best_moves = score, [mv]
            elif score == best:
                best_moves.append(mv)
        if self.noise > 0 and self.rng.random() < self.noise:
            return int(self.rng.choice(legal))
        return int(self.rng.choice(best_moves))

    @staticmethod
    def _score(mine: int, theirs: int, mv: int) -> float:
        from .game import WIN_AT

        s = 0.0
        for w in WIN_AT[mv]:
            c = bin(mine & w).count("1")
            o = bin(theirs & w).count("1")
            if o == 0:
                s += (1, 3, 30, 400, 5000)[c]
            if c == 1:
                s -= (0, 1, 8, 80, 900)[o] * 0.8
        # prefer the centre early
        r, c = divmod(mv, BOARD)
        s += max(0.0, 4.0 - (abs(r - 7) + abs(c - 7)) * 0.25)
        return s


class NetAgent:
    """Wraps an MCTS instance as an agent."""

    def __init__(self, mcts, name: str = "net") -> None:
        self.mcts = mcts
        self.name = name

    def choose(self, state: GameState, sims: int = 400, temperature: float = 0.0) -> int:
        from .mcts import choose_move

        visits = self.mcts.run(state, sims)
        mv = choose_move(visits, temperature, np.random.default_rng())
        if mv < 0:
            moves = state.legal_moves()
            return moves[0] if moves else -1
        return mv


def make_agent(kind: str, mcts=None) -> object:
    if kind == "random":
        return RandomAgent()
    if kind == "greedy":
        return GreedyAgent(noise=0.05)
    if kind == "net":
        return NetAgent(mcts)
    raise ValueError(f"unknown agent {kind}")
