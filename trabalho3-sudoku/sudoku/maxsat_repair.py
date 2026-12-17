"""Reparo heurístico inspirado em MaxSAT: R1–R4 hard e R5 soft."""
from __future__ import annotations
from collections import Counter
import copy
import random
from .kb import build_kb, N, rule_of


def _eval_literal(board, lit):
    r, c, k, sign = lit
    value = board[r - 1][c - 1] == k
    return value if sign == 1 else not value


def clause_satisfied(board, clause):
    return any(_eval_literal(board, lit) for lit in clause)


def violated_clauses(board, clauses):
    return [i for i, cl in enumerate(clauses) if not clause_satisfied(board, cl)]


def count_violations(board, clauses):
    return len(violated_clauses(board, clauses))


def _cells_of_clause(clause):
    return sorted({(r, c) for r, c, _, _ in clause})


def _degrees(clauses, violadas):
    return Counter(cell for i in violadas for cell in _cells_of_clause(clauses[i]))


def heuristic_degree(board, clauses, violadas, k=1):
    """Coordenadas 1-indexadas; desempate lexicográfico."""
    degrees = _degrees(clauses, violadas)
    return sorted(degrees, key=lambda x: (-degrees[x], x))[:k]


def heuristic_random(board, clauses, violadas, k=1, rng=None):
    candidates = sorted(_degrees(clauses, violadas))
    rng = rng or random.Random(0)
    return rng.sample(candidates, min(k, len(candidates)))


def heuristic_greedy(board, clauses, violadas, k=1):
    candidates = _degrees(clauses, violadas)
    def score(cell):
        r, c = cell
        reset = [list(row) for row in board]
        reset[r - 1][c - 1] = 0
        remaining = [cl for cl in clauses if not (len(cl) == 1 and cl[0][:2] == cell)]
        return count_violations(reset, remaining), -candidates[cell], cell
    return sorted(candidates, key=score)[:k]


HEURISTICS = {"degree": heuristic_degree, "random": heuristic_random, "greedy": heuristic_greedy}


def repair(board, solver_fn, clauses=None, heuristic="degree",
           max_iter=10, k_reset=1, seed=0, verbose=True):
    if heuristic not in HEURISTICS or k_reset < 1 or max_iter < 0:
        raise ValueError("Parâmetros de reparo inválidos.")
    original = [list(row) for row in board]
    current = copy.deepcopy(original)
    original_kb = build_kb(original) if clauses is None else clauses
    hard = build_kb([[0]*4 for _ in range(4)])
    history, removed = [], []
    rng = random.Random(seed)
    total_iters = 0
    for i in range(max_iter + 1):
        active = hard + [cl for cl in original_kb if len(cl) == 1
                         and current[cl[0][0]-1][cl[0][1]-1] != 0]
        result = solver_fn(copy.deepcopy(current))
        proposal = [list(row) for row in result["board"]]
        total_iters += result.get("iters", 0)
        violations = violated_clauses(proposal, active)
        candidates = {cell for cell in _degrees(active, violations)
                      if current[cell[0]-1][cell[1]-1] != 0}
        # Compute ranking before restricting to active clues: no empty cell is reset.
        fn = HEURISTICS[heuristic]
        ranked = fn(proposal, active, violations, k=16, **({"rng": rng} if heuristic == "random" else {}))
        selected = [p for p in ranked if p in candidates][:k_reset] if i < max_iter else []
        # If no involved clue remains, rerun with a new seed (provided by the caller),
        # without inventing a reset or changing a hard rule.
        entry = dict(iter=i, n_viol=len(violations), board=proposal,
                     input_board=copy.deepcopy(current), reset_cells=selected,
                     rule_viol=dict(Counter(rule_of(j) for j in violations)),
                     solver_trace=result.get("trace", []))
        history.append(entry)
        if verbose:
            print(f"iter {i}: {len(violations)} violações; reset {selected}")
        if not violations:
            break
        for r, c in selected:
            removed.append((r, c, current[r-1][c-1]))
            current[r-1][c-1] = 0
    return dict(solved=not violations, board=proposal, n_repairs=len(removed),
                history=history, n_viol=len(violations),
                n_viol_original=count_violations(proposal, original_kb),
                n_viol_hard=count_violations(proposal, hard),
                removed=removed, iters=total_iters, relaxed_board=current)
