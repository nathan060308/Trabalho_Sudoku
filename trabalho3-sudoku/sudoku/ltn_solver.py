"""LTN para Sudoku: predicado LTNtorch, fórmulas fuzzy e Adam do PyTorch.

As operações usam a distribuição LTNtorch (importada como ltn).
Os grupos de proposições são os mesmos de R1–R4 em kb.py.
"""
from __future__ import annotations
from functools import reduce, lru_cache
import time

import ltn
import numpy as np
import torch

from .kb import N, rule_groups, var_index, validate_board

# Solução reproduzível em CPU, inclusive se a máquina dispõe de GPU.
ltn.device = torch.device("cpu")
torch.set_num_threads(1)
GROUPS = torch.tensor([[[var_index(*lit[:3]) - 1 for lit in group]
                        for group in family] for family in rule_groups()],
                      dtype=torch.long)
AND = ltn.fuzzy_ops.AndProd(stable=False)
OR = ltn.fuzzy_ops.OrProbSum(stable=False)
NOT = ltn.fuzzy_ops.NotStandard()
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=False), quantifier="f")
SatAgg = ltn.fuzzy_ops.SatAgg(ltn.fuzzy_ops.AggregPMeanError(p=2, stable=False))


class LTNSudoku(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        # Mesmas inicializações por semente da primeira versão.
        z = np.random.default_rng(seed).normal(0, 0.8, (N, N, N))
        self.x_tensor = torch.nn.Parameter(torch.tensor(z, dtype=torch.float32))

    def x(self, r, c, k):
        """Predicado fundamental x(r,c,k), com grau de verdade em [0,1]."""
        return torch.sigmoid(self.x_tensor[r.long(), c.long(), k.long()])

    def forward(self, r, c, k):
        return self.x(r, c, k)

    def x_block(self, b, dr, dc, k):
        return self.x((b.long() // 2) * 2 + dr.long(),
                      (b.long() % 2) * 2 + dc.long(), k)


@lru_cache(maxsize=32)
def _variable(label, n):
    return ltn.Variable(label, torch.arange(n), add_batch_dim=False)


def ground_predicate(x_fn, sizes=(N, N, N), labels=("r", "c", "k")):
    """Grounding de todas as combinações r,c,k usando ltn.Predicate."""
    if isinstance(x_fn, ltn.Predicate):
        p = x_fn
    elif isinstance(x_fn, torch.nn.Module):
        p = ltn.Predicate(model=x_fn)
    else:
        p = ltn.Predicate(func=lambda *args: x_fn(*args))
    variables = [_variable(label, n) for label, n in zip(labels, sizes)]
    grounded = p(*variables)
    # Respeita a ordem lógica dos índices, independentemente do broadcasting.
    return grounded.value.permute(*[grounded.free_vars.index(label) for label in labels])


def group_truth(q):
    """Existe um valor E não existem dois valores simultaneamente verdadeiros.

    q: graus de verdade de cada grupo, no último eixo. A disjunção finita
    de todos os membros usa OR probabilístico; a conjunção dos pares
    NOT(AND) usa o produto. São as fórmulas proposicionais R1–R4 da KB.
    """
    n = q.shape[-1]
    at_least = reduce(OR, q.unbind(dim=-1))
    a, b = torch.triu_indices(n, n, offset=1)
    pair_safe = NOT(AND(q[..., a], q[..., b]))
    at_most = reduce(AND, pair_safe.unbind(dim=-1))
    return AND(at_least, at_most)


def universal_group_truth(truth):
    """Quantifica universalmente as instâncias de uma família de regras."""
    variable = _variable("group", truth.numel())
    return Forall(variable, ltn.LTNObject(truth.reshape(-1), ["group"])).value


def _family(x_fn, family):
    p = x_fn if isinstance(x_fn, torch.Tensor) else ground_predicate(x_fn)
    return universal_group_truth(group_truth(p.reshape(-1)[GROUPS[family]]))


def compute_R1(x_fn, r=None, c=None, k=None, k1=None, k2=None):
    """Cada célula contém exatamente um número."""
    return _family(x_fn, 0)


def compute_R2(x_fn, r=None, c=None, k=None, c1=None, c2=None):
    """Cada número ocorre exatamente uma vez em cada linha."""
    return _family(x_fn, 1)


def compute_R3(x_fn, r=None, c=None, k=None, r1=None, r2=None):
    """Cada número ocorre exatamente uma vez em cada coluna."""
    return _family(x_fn, 2)


def compute_R4(x_fn_block, b=None, k=None, dr=None, dc=None,
               dr1=None, dc1=None, dr2=None, dc2=None):
    """Cada número ocorre exatamente uma vez por bloco 2x2."""
    if isinstance(x_fn_block, torch.Tensor):
        return _family(x_fn_block, 3)
    # Grounding alternativo conforme o predicado de blocos do template.
    q = ground_predicate(x_fn_block, (4, 2, 2, 4), ("b", "dr", "dc", "k"))
    q = q.reshape(2, 2, 2, 2, N).permute(0, 2, 1, 3, 4).reshape(N, N, N)
    return _family(q, 3)


def _mask(board):
    mask = torch.zeros((N, N, N))
    for r in range(N):
        for c in range(N):
            if board[r][c]:
                mask[r, c, board[r][c] - 1] = 1
    return mask


def prefilled_loss(x_tensor, board):
    return (((1 - torch.sigmoid(x_tensor)) * _mask(board)) ** 2).sum()


def rule_satisfactions(model, predicate=None):
    # R1, R2, R3, R4 na ordem do eixo "family"; quantificar os
    # 16 grupos de cada regra em lote equivale a chamar compute_R1..R4.
    p = ground_predicate(model if predicate is None else predicate)
    truth = group_truth(p.reshape(-1)[GROUPS])
    formula = ltn.LTNObject(truth, ["family", "group"])
    return tuple(Forall(_variable("group", 16), formula).value.unbind())


def _loss_and_sat(model, mask, lam, predicate=None):
    sat = SatAgg(*rule_satisfactions(model, predicate))
    penalty = (((1-torch.sigmoid(model.x_tensor))*mask)**2).sum()
    return 1 - sat + lam*penalty, sat


def ltn_loss(model, board, lambda_prefilled=10.0):
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * Lprefilled.

    Retorna um tensor escalar diferenciável; loss.backward() calcula
    automaticamente o gradiente dos 64 parâmetros.
    """
    return _loss_and_sat(model, _mask(board), lambda_prefilled)[0]


def extract_solution(model, board):
    with torch.no_grad():
        proposal = torch.sigmoid(model.x_tensor).argmax(dim=-1) + 1
        original = torch.tensor(board, dtype=torch.long)
        return torch.where(original != 0, original, proposal).tolist()


def solve(board, max_iter=2000, lr=0.05, lambda_prefilled=10.0, seed=0,
          timeout=None):
    validate_board(board)
    start = time.perf_counter()
    model = LTNSudoku(seed)
    mask = _mask(board)
    with torch.no_grad():
        model.x_tensor.add_(mask * 3 - (mask.sum(dim=-1, keepdim=True) - mask) * 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    predicate = ltn.Predicate(model=model)
    best, trace = None, []
    indices = GROUPS.numpy()
    for step in range(max_iter + 1):
        optimizer.zero_grad()
        loss, sat = _loss_and_sat(model, mask, lambda_prefilled, predicate)
        proposal = extract_solution(model, board)
        flat = np.eye(4, dtype=np.int8)[np.asarray(proposal)-1].ravel()
        counts = flat[indices].sum(axis=-1)
        nv = int(((counts == 0) + counts * (counts - 1) // 2).sum())
        score = float(sat.detach())
        if best is None or (nv, -score) < (best["n_viol"], -best["sat"]):
            best = {"board": proposal, "sat": score, "n_viol": nv}
        trace.append((step, score, nv))
        if nv == 0 or step == max_iter or (timeout is not None and time.perf_counter() - start >= timeout):
            break
        loss.backward()
        optimizer.step()
    return dict(best, iters=step, converged=best["n_viol"] == 0, trace=trace)
