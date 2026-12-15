"""Monte Carlo tree search with PUCT, batched leaf evaluation and proof propagation.

Design notes
------------
* Nodes keep bitboards in the *mover's* frame, so expansion is O(1) and no
  board object has to be cloned.
* Children are created lazily. An expansion stores only the prior, the move
  and the bookkeeping slots; a child node exists once it is first selected.
  On a 15x15 board this cuts node creation by ~200x.
* ``proven`` implements a light MCTS-solver: +1 when the mover has a forced
  win, -1 for a forced loss, 2 for a forced draw. Proven nodes are returned
  immediately and never re-expanded.
* Batched descent uses virtual loss so a wave of simulations spreads out
  instead of re-walking the same branch.
"""

from __future__ import annotations

import math

import numpy as np

from .game import (
    BOARD,
    FULL_MASK,
    N,
    GameState,
    bit_indices,
    has_five,
    immediate_wins,
    planes_from,
)

PROVEN_SCORE = {1: 1.0, -1: -1.0, 2: 0.0}


class NetEvaluator:
    """Wraps a torch net as ``evaluate(planes) -> (logits, values)``."""

    def __init__(self, net, device, tta: int = 1) -> None:
        import torch

        from .game import SYMS

        self.net = net
        self.device = device
        self.tta = max(1, int(tta))
        self.torch = torch
        self.syms = SYMS
        net.eval()

    def evaluate(self, planes: np.ndarray):
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(np.ascontiguousarray(planes)).to(self.device)
            if self.tta <= 1:
                p, v, _ = self.net(x)
                return p.float().cpu().numpy(), v.float().cpu().numpy()
            b = x.shape[0]
            flat = x.view(b, 4, N)
            xs, perms = [], []
            for k in range(self.tta):
                perm = self.syms[k]
                idx = t.as_tensor(perm, device=self.device)
                xs.append(flat[:, :, idx].view_as(x))
                perms.append(perm)
            p, v, _ = self.net(t.cat(xs, 0))
            p = p.view(self.tta, b, N)
            outs = []
            for k in range(self.tta):
                inv = t.as_tensor(np.argsort(perms[k]), device=self.device)
                outs.append(p[k][:, inv])
            p = t.stack(outs).mean(0)
            v = v.view(self.tta, b).mean(0)
            return p.float().cpu().numpy(), v.float().cpu().numpy()


class MCTS:
    def __init__(self, evaluator, cfg: dict) -> None:
        m = cfg["mcts"]
        self.cpuct = float(m["cpuct"])
        self.batch = int(m["batch"])
        self.alpha = float(m["dirichlet_alpha"])
        self.eps = float(m["dirichlet_eps"])
        self.vloss = float(m["vloss"])
        self.ev = evaluator
        self.cap = int(m["capacity_sims"]) * 2 + 512
        self.bm: list[int] = []
        self.bo: list[int] = []
        self.last: list[int] = []
        self.black: list[bool] = []
        self._alloc_nodes(self.cap)
        self._alloc_pool(self.cap * 24)

    # ---- storage -------------------------------------------------------
    def _alloc_nodes(self, cap: int) -> None:
        self.n = np.zeros(cap, np.float32)
        self.w = np.zeros(cap, np.float32)
        self.cs = np.full(cap, -1, np.int32)
        self.nc = np.zeros(cap, np.int32)
        self.proven = np.zeros(cap, np.int8)
        self.cap = cap

    def _alloc_pool(self, cap: int) -> None:
        self.cp = np.zeros(cap, np.float32)
        self.cn = np.zeros(cap, np.float32)
        self.cw = np.zeros(cap, np.float32)
        self.cmove = np.full(cap, -1, np.int16)
        self.cnode = np.full(cap, -1, np.int32)
        self.pool_cap = cap
        self.pool_next = 0

    def _grow_nodes(self) -> None:
        old = self.cap
        new = old * 2
        for name in ("n", "w", "cs", "nc", "proven"):
            a = getattr(self, name)
            b = np.zeros(new, a.dtype)
            b[:old] = a
            setattr(self, name, b)
        self.cap = new

    def _pool_alloc(self, k: int) -> int:
        if self.pool_next + k > self.pool_cap:
            new = max(self.pool_cap * 2, self.pool_next + k)
            for name in ("cp", "cn", "cw", "cmove", "cnode"):
                a = getattr(self, name)
                b = np.zeros(new, a.dtype)
                if name in ("cmove", "cnode"):
                    b[:] = -1
                b[: a.size] = a
                setattr(self, name, b)
            self.pool_cap = new
        o = self.pool_next
        self.pool_next += k
        return o

    def _new_node(self, parent_bm: int, parent_bo: int, move: int, black: bool) -> int:
        i = self.next_node
        if i >= self.cap:
            self._grow_nodes()
        self.next_node += 1
        self.bm.append(parent_bo)
        self.bo.append(parent_bm | (1 << move))
        self.last.append(move)
        self.black.append(black)
        self.n[i] = 0.0
        self.w[i] = 0.0
        self.cs[i] = -1
        self.nc[i] = 0
        self.proven[i] = 0
        return i

    # ---- tree ops ------------------------------------------------------
    def _reset(self) -> None:
        self.next_node = 0
        self.pool_next = 0
        self.bm.clear()
        self.bo.clear()
        self.last.clear()
        self.black.clear()
        self.root_value = 0.0
        self._forced: list[int] = []

    def _select(self, node: int) -> int:
        s = int(self.cs[node])
        k = int(self.nc[node])
        if k == 1:
            return s
        cp, cn, cw = self.cp, self.cn, self.cw
        pv = cp[s : s + k]
        nv = cn[s : s + k]
        q = cw[s : s + k] / np.maximum(nv, 1.0)
        u = self.cpuct * pv * (math.sqrt(float(self.n[node]) + 1.0) / (1.0 + nv))
        return s + int(np.argmax(q + u))

    def _materialize(self, parent: int, slot: int) -> int:
        mv = int(self.cmove[slot])
        c = self._new_node(self.bm[parent], self.bo[parent], mv, not self.black[parent])
        self.cnode[slot] = c
        if has_five(self.bo[c], mv):
            self.proven[c] = -1  # the child's mover has already lost
        return c

    def _descend(self):
        node = 0
        path: list[int] = []
        edges: list[int] = []
        while True:
            pr = self.proven[node]
            if pr != 0:
                return node, path, edges, PROVEN_SCORE[int(pr)]
            if self.cs[node] < 0:
                return node, path, edges, None
            j = self._select(node)
            path.append(node)
            edges.append(j)
            self.cn[j] += 1.0
            self.cw[j] -= self.vloss
            c = int(self.cnode[j])
            if c < 0:
                c = self._materialize(node, j)
            node = c

    def _expand(self, node: int, logits: np.ndarray) -> float | None:
        """Create the child *slots*. Returns a terminal value if the game ended."""
        if self.cs[node] >= 0 or self.proven[node] != 0:
            return None
        bm = self.bm[node]
        bo = self.bo[node]
        legal = FULL_MASK & ~(bm | bo)
        if legal == 0:
            self.proven[node] = 2
            return 0.0
        idx = bit_indices(legal)
        k = len(idx)
        lg = logits[idx].astype(np.float64)
        lg -= lg.max()
        e = np.exp(lg)
        pr = e / e.sum()
        s = self._pool_alloc(k)
        self.cs[node] = s
        self.nc[node] = k
        self.cp[s : s + k] = pr
        self.cn[s : s + k] = 0.0
        self.cw[s : s + k] = 0.0
        self.cmove[s : s + k] = idx
        self.cnode[s : s + k] = -1
        return None

    def _backup(self, path: list[int], edges: list[int], node: int, value: float) -> None:
        v = value
        self.n[node] += 1.0
        self.w[node] += v
        changed = self.proven[node] != 0
        for parent, j in zip(reversed(path), reversed(edges)):
            v = -v
            self.cn[j] += 1.0
            self.cw[j] += v
            self.n[parent] += 1.0
            self.w[parent] += v
            if changed:
                was = self.proven[parent]
                self._update_proven(parent)
                changed = was == 0 and self.proven[parent] != 0

    def _update_proven(self, node: int) -> None:
        """A child's mover is our opponent: a proved loss there means we win."""
        if self.proven[node] != 0 or self.cs[node] < 0:
            return
        s = int(self.cs[node])
        k = int(self.nc[node])
        idx = self.cnode[s : s + k]
        pv = np.zeros(k, np.int8)
        mask = idx >= 0
        if mask.any():
            pv[mask] = self.proven[idx[mask]]
        if (pv == -1).any():  # we have a move with a proved win
            self.proven[node] = 1
        elif (pv != 0).all():  # every child proved, none of them wins for us
            self.proven[node] = 2 if (pv == 2).any() else -1

    def _add_noise(self, node: int) -> None:
        s = int(self.cs[node])
        k = int(self.nc[node])
        noise = np.random.default_rng().dirichlet([self.alpha] * k).astype(np.float32)
        p = self.cp[s : s + k]
        p *= 1.0 - self.eps
        p += self.eps * noise

    # ---- public --------------------------------------------------------
    def run(self, state: GameState, sims: int, add_noise: bool = False) -> np.ndarray:
        """Search ``sims`` playouts from ``state``. Returns visit counts (225,)."""
        self._reset()
        bm, bo = state.mover_bitboards()
        wins = immediate_wins(bm, bo)
        if wins:  # never spend a simulation on a forced win
            moves = bit_indices(wins)
            out = np.zeros(N, np.float32)
            for mv in moves:
                out[mv] = 1.0
            self.root_value = 1.0
            self._forced = moves
            self.cs[0] = -1
            return out

        self._create_root(state)
        term = self._expand(0, self._root_logits)
        if add_noise and self.cs[0] >= 0:
            self._add_noise(0)
        if term is not None:
            self.root_value = term
            return np.zeros(N, np.float32)

        done = 0
        while done < sims:
            wave = min(self.batch, sims - done)
            items = [self._descend() for _ in range(wave)]
            for _node, _path, edges, _val in items:
                for j in edges:
                    self.cn[j] -= 1.0
                    self.cw[j] += self.vloss

            todo = []
            for node, path, edges, val in items:
                if val is None:
                    todo.append((node, path, edges))
                else:
                    self._backup(path, edges, node, val)

            if todo:
                planes = np.stack([self._planes(t[0]) for t in todo])
                logits, values = self.ev.evaluate(planes)
                for (node, path, edges), lg, vv in zip(todo, logits, values):
                    tv = self._expand(node, lg)
                    self._backup(path, edges, node, tv if tv is not None else float(vv))
            done += wave

        self.root_value = self._root_value()
        return self.visits()

    def _create_root(self, state: GameState) -> None:
        self.next_node = 0
        bm, bo = state.mover_bitboards()
        self.bm.append(bm)
        self.bo.append(bo)
        self.last.append(state.last)
        self.black.append(state.to_move == 0)
        self.next_node = 1
        self.n[0] = 0.0
        self.w[0] = 0.0
        self.cs[0] = -1
        self.nc[0] = 0
        self.proven[0] = 0
        planes = planes_from(bm, bo, state.last, state.to_move == 0)
        logits, values = self.ev.evaluate(planes[None, ...])
        self._root_logits = logits[0]
        self.root_net_value = float(values[0])

    def _planes(self, node: int) -> np.ndarray:
        return planes_from(self.bm[node], self.bo[node], self.last[node], self.black[node])

    def _root_value(self) -> float:
        n = float(self.n[0])
        if n <= 0:
            return getattr(self, "root_net_value", 0.0)
        return float(self.w[0]) / n

    def _root_slots(self):
        if self.cs[0] < 0:
            return None
        s = int(self.cs[0])
        return s, s + int(self.nc[0])

    def visits(self) -> np.ndarray:
        out = np.zeros(N, np.float32)
        r = self._root_slots()
        if r is None:
            return out
        s, e = r
        out[self.cmove[s:e]] = self.cn[s:e]
        if self._forced:
            out[:] = 0.0
            for mv in self._forced:
                out[mv] = 1.0
        return out

    def q_values(self) -> np.ndarray:
        out = np.zeros(N, np.float32)
        r = self._root_slots()
        if r is None or self._forced:
            return out
        s, e = r
        n = self.cn[s:e]
        out[self.cmove[s:e]] = np.where(n > 0, self.cw[s:e] / np.maximum(n, 1.0), 0.0)
        return out

    def priors(self) -> np.ndarray:
        out = np.zeros(N, np.float32)
        r = self._root_slots()
        if r is None:
            return out
        s, e = r
        out[self.cmove[s:e]] = self.cp[s:e]
        return out

    def proven_moves(self) -> list[int]:
        """Moves at the root that are proved wins for the mover."""
        if self._forced:
            return list(self._forced)
        out = []
        r = self._root_slots()
        if r is None:
            return out
        s, e = r
        for j in range(s, e):
            c = int(self.cnode[j])
            if c >= 0 and self.proven[c] == -1:
                out.append(int(self.cmove[j]))
        return out


def choose_move(visits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    if visits.sum() <= 0:
        return -1
    if temperature <= 1e-3:
        return int(np.argmax(visits))
    v = visits.astype(np.float64) ** (1.0 / temperature)
    v /= v.sum()
    return int(rng.choice(len(v), p=v))


def policy_from_visits(visits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    v = visits.astype(np.float64)
    if temperature > 0:
        v = v ** (1.0 / temperature)
    s = v.sum()
    return (v / s if s > 0 else v).astype(np.float32)
