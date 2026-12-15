"""Replay buffer of self-play positions, stored compactly in numpy ring arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .game import NUM_SYMS, N


class ReplayBuffer:
    """Fixed-capacity ring buffer.

    Stores the minimum needed to rebuild network inputs:
    the board as uint8 (1 = mover, 2 = opponent), the last move, and the
    colour of the mover. Policies are float16, values float32.
    """

    def __init__(self, capacity: int, aux: bool = False) -> None:
        self.cap = int(capacity)
        self.aux = aux
        self.board = np.zeros((self.cap, N), np.uint8)
        self.policy = np.zeros((self.cap, N), np.float16)
        self.value = np.zeros(self.cap, np.float32)
        self.last = np.full(self.cap, 255, np.uint8)
        self.black = np.zeros(self.cap, np.uint8)
        self.iter = np.zeros(self.cap, np.int32)
        if aux:
            self.aux_t = np.zeros((self.cap, 2), np.uint8)
        self.size = 0
        self.head = 0

    def __len__(self) -> int:
        return self.size

    def add(self, records: list[dict], iteration: int = 0) -> None:
        for r in records:
            i = self.head
            self.board[i] = r["board"]
            self.policy[i] = r["policy"]
            self.value[i] = r["value"]
            self.last[i] = r["last"]
            self.black[i] = 1 if r["black"] else 0
            self.iter[i] = iteration
            if self.aux and "aux" in r:
                self.aux_t[i] = r["aux"]
            self.head = (self.head + 1) % self.cap
            self.size = min(self.size + 1, self.cap)

    def sample(self, batch: int, rng: np.random.Generator, recent_bias: float = 0.0):
        """Return (boards, policies, values, lasts, blacks[, aux])."""
        idx_pool = np.arange(self.size)
        if recent_bias > 0 and self.size > 1:
            w = np.exp(recent_bias * (self.iter[idx_pool] - self.iter[idx_pool].max()))
            w /= w.sum()
            idx = rng.choice(idx_pool, size=batch, p=w)
        else:
            idx = rng.integers(0, self.size, size=batch)
        b = self.board[idx]
        p = self.policy[idx].astype(np.float32)
        v = self.value[idx]
        la = self.last[idx]
        bl = self.black[idx]

        k = rng.integers(0, NUM_SYMS, size=batch) if NUM_SYMS > 1 else None
        if k is not None:
            from .game import SYMS

            for j in range(batch):
                perm = SYMS[int(k[j])]
                b[j] = b[j][perm]
                p[j] = p[j][perm]
        out = (b, p, v, la, bl)
        if self.aux:
            out = out + (self.aux_t[idx].astype(np.float32),)
        return out

    # ---- persistence ---------------------------------------------------
    def save(self, path: str | Path) -> None:
        d = {}
        for name in ("board", "policy", "value", "last", "black", "iter"):
            d[name] = getattr(self, name)[: self.size] if self.size < self.cap else getattr(self, name)
        if self.aux:
            d["aux_t"] = self.aux_t[: self.size]
        d["head"] = np.array([self.head])
        d["cap"] = np.array([self.cap])
        np.savez_compressed(path, **d)

    def load(self, path: str | Path) -> None:
        z = np.load(path)
        n = len(z["value"])
        self.board[:n] = z["board"]
        self.policy[:n] = z["policy"]
        self.value[:n] = z["value"]
        self.last[:n] = z["last"]
        self.black[:n] = z["black"]
        self.iter[:n] = z["iter"]
        if self.aux and "aux_t" in z:
            self.aux_t[:n] = z["aux_t"]
        self.size = n
        self.head = int(z["head"][0]) if n >= self.cap else n % self.cap


def board_bytes(bm: int, bo: int) -> np.ndarray:
    """uint8[225]: 1 = mover stones, 2 = opponent stones."""
    from .game import bit_indices

    out = np.zeros(N, np.uint8)
    for i in bit_indices(bm):
        out[i] = 1
    for i in bit_indices(bo):
        out[i] = 2
    return out


def planes_batch(boards: np.ndarray, lasts: np.ndarray, blacks: np.ndarray) -> np.ndarray:
    """Rebuild the 4-plane network input for a batch of stored positions."""
    b = boards.shape[0]
    x = np.zeros((b, 4, N), np.float32)
    x[:, 0] = boards == 1
    x[:, 1] = boards == 2
    valid = lasts < 250
    if valid.any():
        rows = np.nonzero(valid)[0]
        x[rows, 2, lasts[rows].astype(np.int64)] = 1.0
    x[:, 3] = blacks[:, None]
    return x.reshape(b, 4, 15, 15)
