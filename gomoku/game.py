"""Gomoku rules engine.

15x15 freestyle gomoku (five or more in a row wins), stored as two bitboards.
Everything is normalised to the *mover's* perspective so the network never has
to learn the game twice.

Index convention: cell i = row * 15 + col, rows top to bottom, cols left to right.
Player 0 is Black (moves first), player 1 is White.
"""

from __future__ import annotations

import numpy as np

BOARD = 15
N = BOARD * BOARD
FULL_MASK = (1 << N) - 1
BIT_TO_IDX = {1 << i: i for i in range(N)}


def _build_windows() -> list[list[int]]:
    """All 5-cell lines on the board (572 of them)."""
    wins: list[list[int]] = []
    for r in range(BOARD):
        for c in range(BOARD - 4):
            wins.append([r * BOARD + c + k for k in range(5)])
    for r in range(BOARD - 4):
        for c in range(BOARD):
            wins.append([(r + k) * BOARD + c for k in range(5)])
    for r in range(BOARD - 4):
        for c in range(BOARD - 4):
            wins.append([(r + k) * BOARD + c + k for k in range(5)])
    for r in range(BOARD - 4):
        for c in range(4, BOARD):
            wins.append([(r + k) * BOARD + c - k for k in range(5)])
    return wins


WINDOWS = _build_windows()
WINDOW_MASKS = tuple(
    sum(1 << i for i in w) for w in WINDOWS
)

# WIN_AT[i] = bitmasks of every 5-window that contains cell i.
WIN_AT: list[tuple[int, ...]] = [[] for _ in range(N)]
for _w in WINDOWS:
    _m = 0
    for _i in _w:
        _m |= 1 << _i
    for _i in _w:
        WIN_AT[_i].append(_m)
WIN_AT = [tuple(w) for w in WIN_AT]

# 8 dihedral transforms as index permutations: arr[SYMS[k]] is the transformed array.
_SYMS = []
_idx = np.arange(N).reshape(BOARD, BOARD)
for _k in range(4):
    _rot = np.rot90(_idx, _k)
    _SYMS.append(_rot.reshape(-1).copy())
    _SYMS.append(np.fliplr(_rot).reshape(-1).copy())
SYMS = np.stack(_SYMS).astype(np.int32)  # [8, N]
NUM_SYMS = SYMS.shape[0]


def bit_indices(mask: int) -> list[int]:
    """Expand a bitmask into a list of cell indices (ascending)."""
    out = []
    while mask:
        lsb = mask & -mask
        out.append(BIT_TO_IDX[lsb])
        mask ^= lsb
    return out


def has_five(bb: int, move: int) -> bool:
    """True if the player holding bitboard ``bb`` has five in a row through ``move``."""
    for w in WIN_AT[move]:
        if bb & w == w:
            return True
    return False


def immediate_wins(bm: int, bo: int) -> int:
    """Bitmask of moves that complete five in a row for the player holding ``bm``.

    Scans the 572 windows once rather than testing every empty cell.
    """
    occupied = bm | bo
    out = 0
    for w in WINDOW_MASKS:
        if (bm & w).bit_count() == 4:
            gap = w & ~occupied
            if gap and gap & (gap - 1) == 0:  # exactly one empty cell in the window
                out |= gap
    return out


class GameState:
    """Mutable board with cheap play/undo."""

    __slots__ = ("bb", "to_move", "last", "count", "won", "history")

    def __init__(self) -> None:
        self.bb = [0, 0]
        self.to_move = 0
        self.last = -1
        self.count = 0
        self.won = 0  # 0 none, 1 black wins, 2 white wins
        self.history: list[tuple[int, int]] = []

    # ---- queries -------------------------------------------------------
    def legal_mask(self) -> int:
        return FULL_MASK & ~(self.bb[0] | self.bb[1])

    def legal_moves(self) -> list[int]:
        return bit_indices(self.legal_mask())

    def is_full(self) -> bool:
        return self.count >= N

    def is_terminal(self) -> bool:
        return self.won != 0 or self.is_full()

    def winner(self) -> int:
        return self.won

    def terminal_value(self) -> float | None:
        """Value for the player to move, or None if the game is still running."""
        if self.won:
            return -1.0  # the move that created this position already won
        if self.is_full():
            return 0.0
        return None

    def mover_bitboards(self) -> tuple[int, int]:
        return self.bb[self.to_move], self.bb[1 - self.to_move]

    def planes(self) -> np.ndarray:
        return planes_from(*self.mover_bitboards(), self.last, self.to_move == 0)

    def cells(self) -> np.ndarray:
        """Board as int8[225]: 1 = black, -1 = white, 0 = empty."""
        out = np.zeros(N, np.int8)
        for i in bit_indices(self.bb[0]):
            out[i] = 1
        for i in bit_indices(self.bb[1]):
            out[i] = -1
        return out

    # ---- mutation ------------------------------------------------------
    def play(self, move: int) -> bool:
        """Place a stone. Returns True if that move won the game."""
        p = self.to_move
        self.bb[p] |= 1 << move
        self.history.append((move, p))
        self.count += 1
        self.last = move
        won = has_five(self.bb[p], move)
        if won:
            self.won = p + 1
        self.to_move ^= 1
        return won

    def undo(self) -> None:
        move, p = self.history.pop()
        self.bb[p] &= ~(1 << move)
        self.count -= 1
        self.to_move = p
        self.won = 0
        self.last = self.history[-1][0] if self.history else -1

    def copy(self) -> "GameState":
        g = GameState()
        g.bb = [self.bb[0], self.bb[1]]
        g.to_move = self.to_move
        g.last = self.last
        g.count = self.count
        g.won = self.won
        g.history = list(self.history)
        return g

    # ---- helpers -------------------------------------------------------
    def immediate_win(self, player: int) -> int | None:
        """A move that wins immediately for ``player``, or None."""
        wins = immediate_wins(self.bb[player], self.bb[1 - player])
        return bit_indices(wins)[0] if wins else None


def planes_from(bm: int, bo: int, last: int, mover_is_black: bool) -> np.ndarray:
    """Build the 4-plane network input from the mover's perspective.

    plane 0: my stones
    plane 1: opponent stones
    plane 2: the opponent's last move (if any)
    plane 3: constant, 1.0 when I am Black
    """
    arr = np.zeros((4, BOARD, BOARD), np.float32)
    flat = arr.reshape(4, -1)
    for i in bit_indices(bm):
        flat[0, i] = 1.0
    for i in bit_indices(bo):
        flat[1, i] = 1.0
    if last >= 0:
        flat[2, last] = 1.0
    if mover_is_black:
        flat[3, :] = 1.0
    return arr


def augment(boards: np.ndarray, policies: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Apply dihedral symmetry ``k`` to a batch of flat boards / policies."""
    perm = SYMS[k]
    return boards[:, perm], policies[:, perm]


def coord(move: int) -> tuple[int, int]:
    return divmod(move, BOARD)


def move_of(row: int, col: int) -> int:
    return row * BOARD + col


def move_name(move: int) -> str:
    r, c = divmod(move, BOARD)
    return f"{chr(ord('A') + c)}{BOARD - r}"
