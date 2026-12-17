"""LBM lógico e simulated annealing de estados booleanos por Metropolis."""
from __future__ import annotations
import math
import time
from itertools import combinations
import numpy as np
from .kb import var_index, N, validate_board


class LogicalBoltzmannMachine:
    def __init__(self, clauses, lam=10.0):
        if lam <= 0:
            raise ValueError("lambda deve ser positivo")
        self.clauses, self.lam = clauses, lam
        self._clause_idx = self._precompute()
        # Máscaras de bits para avaliar somente cláusulas afetadas por um movimento.
        self._masks = [(sum(1 << j for j, s in cl if s == 1),
                        sum(1 << j for j, s in cl if s == -1))
                       for cl in self._clause_idx]
        moves = [1 << j for j in range(64)]
        moves += [(1 << a) | (1 << b) for base in range(0, 64, 4)
                  for a, b in combinations(range(base, base + 4), 2)]
        self._moves = moves
        self._cell_pairs = list(combinations(range(16), 2))
        self._affected = {mv: [cl for cl in self._masks if mv & (cl[0] | cl[1])]
                          for mv in moves}

    def _precompute(self):
        return [[(var_index(r, c, k) - 1, sign) for r, c, k, sign in cl]
                for cl in self.clauses]

    def clause_violation(self, x, i):
        x = np.asarray(x).reshape(-1)
        return float(math.prod(1 - (x[j] if s == 1 else 1 - x[j])
                               for j, s in self._clause_idx[i]))

    def energy(self, x):
        return self.lam * sum(self.clause_violation(x, i)
                              for i in range(len(self.clauses)))

    def n_violations(self, x):
        return sum(self.clause_violation(x, i) > 0 for i in range(len(self.clauses)))

    @staticmethod
    def _count(state, masks):
        return sum((state & p) == 0 and (state & n) == n for p, n in masks)

    def sample(self, x_init, n_steps=20_000, tau_init=5.0, tau_final=0.05,
               rng=None, timeout=None, one_hot=False, fixed_mask=0):
        if n_steps < 0 or tau_init <= 0 or tau_final <= 0:
            raise ValueError("Parâmetros de annealing inválidos.")
        rng = np.random.default_rng() if rng is None else rng
        start = time.perf_counter()
        state = sum(int(x) << j for j, x in enumerate(np.asarray(x_init, dtype=int).reshape(-1)))
        current = best_n = self._count(state, self._masks)
        best = state
        trace = [(0, self.lam * current, current)]
        if current:
            choice = rng.integers(len(self._moves) + len(self._cell_pairs) * 2, size=n_steps)
            uniforms = rng.random(n_steps)
            for t, (idx, u) in enumerate(zip(choice, uniforms), 1):
                if idx < len(self._moves):
                    move = self._moves[int(idx)]
                    if one_hot and (int(idx) < 64 or (state & move).bit_count() != 1):
                        move = 0
                else:
                    a, b = self._cell_pairs[(int(idx) - len(self._moves)) % len(self._cell_pairs)]
                    diff = ((state >> (4*a)) ^ (state >> (4*b))) & 15
                    move = (diff << (4*a)) | (diff << (4*b))
                if move & fixed_mask:
                    move = 0
                proposal = state ^ move
                affected = self._affected.get(move)
                if affected is None:
                    affected = [cl for cl in self._masks if move & (cl[0] | cl[1])]
                    self._affected[move] = affected
                delta = self._count(proposal, affected) - self._count(state, affected)
                tau = tau_init * (tau_final / tau_init) ** (t / max(1, n_steps))
                if delta <= 0 or u < math.exp(-self.lam * delta / tau):
                    state, current = proposal, current + delta
                    if current < best_n:
                        best, best_n = state, current
                stop = best_n == 0 or (timeout is not None and time.perf_counter() - start >= timeout)
                trace.append((t, self.lam * current, current))
                if stop:
                    break
        x = np.array([(best >> j) & 1 for j in range(64)], dtype=np.int8)
        return x, self.lam * best_n, trace

    def solve(self, board, n_restarts=3, n_steps=20_000, seed=0, timeout=None):
        from .maxsat_repair import count_violations
        validate_board(board)
        if n_restarts < 1:
            raise ValueError("n_restarts deve ser >= 1")
        rng, best, total = np.random.default_rng(seed), None, 0
        fixed_mask = sum(15 << (4*i) for i,k in enumerate(np.asarray(board).ravel()) if k)
        trace = []
        start = time.perf_counter()
        for restart in range(n_restarts):
            remaining = None if timeout is None else max(0, timeout - (time.perf_counter() - start))
            x, energy, tr = self.sample(board_to_state(board, noise=0, rng=rng),
                                       n_steps=n_steps, tau_init=15.0, rng=rng, timeout=remaining, one_hot=True, fixed_mask=fixed_mask)
            decoded = state_to_board(x, board)
            nv = count_violations(decoded, self.clauses)
            trace += [(s + total, e, n) for s, e, n in tr]
            total += tr[-1][0]
            candidate = dict(x=x, board=decoded, energy=energy, n_viol=nv,
                             raw_n_viol=int(round(energy / self.lam)))
            if best is None or (nv, energy) < (best["n_viol"], best["energy"]):
                best = candidate
            if best["n_viol"] == 0 or (timeout is not None and time.perf_counter() - start >= timeout):
                break
        return dict(best, trace=trace, iters=total, converged=best["n_viol"] == 0)


def board_to_state(board, noise=0.1, rng=None):
    validate_board(board)
    rng = np.random.default_rng() if rng is None else rng
    x = np.zeros((4, 4, 4), dtype=np.int8)
    for r in range(4):
        missing = [k for k in range(1, 5) if k not in board[r]]
        rng.shuffle(missing)
        for c in range(4):
            k = board[r][c] or (missing.pop() if missing else int(rng.integers(1, 5)))
            x[r, c, k - 1] = 1
    return (x.reshape(-1) ^ (rng.random(64) < noise)).astype(np.int8)


def state_to_board(x, original):
    a = np.asarray(x).reshape(4, 4, 4).argmax(axis=-1) + 1
    o = np.asarray(original)
    return np.where(o != 0, o, a).tolist()
