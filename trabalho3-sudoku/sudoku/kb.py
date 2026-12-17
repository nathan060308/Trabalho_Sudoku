"""Base de conhecimento proposicional do Sudoku 4x4 (índices de 1 a 4)."""
from itertools import combinations
from typing import List, Tuple

N, BLOCK, N_BLOCKS = 4, 2, 4
Literal = Tuple[int, int, int, int]
Clause = List[Literal]


def validate_board(board):
    if len(board) != N or any(len(row) != N for row in board):
        raise ValueError("O tabuleiro deve ter 4 linhas e 4 colunas.")
    if any(value not in range(N + 1) for row in board for value in row):
        raise ValueError("Use somente inteiros de 0 a 4.")


def block_cells(b):
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [(r0 + dr, c0 + dc) for dr in (1, 2) for dc in (1, 2)]


def block_of(r, c):
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


def _negative_pairs(group):
    return [[(*a[:3], -1), (*b[:3], -1)] for a, b in combinations(group, 2)]


def clause_cell_has_value(r, c):
    return [(r, c, k, 1) for k in range(1, N + 1)]


def clause_cell_unique(r, c):
    return _negative_pairs(clause_cell_has_value(r, c))


def clause_row_has_value(r, k):
    return [(r, c, k, 1) for c in range(1, N + 1)]


def clause_row_unique(r, k):
    return _negative_pairs(clause_row_has_value(r, k))


def clause_col_has_value(c, k):
    return [(r, c, k, 1) for r in range(1, N + 1)]


def clause_col_unique(c, k):
    return _negative_pairs(clause_col_has_value(c, k))


def clause_block_has_value(b, k):
    return [(r, c, k, 1) for r, c in block_cells(b)]


def clause_block_unique(b, k):
    return _negative_pairs(clause_block_has_value(b, k))


def clause_prefilled(board):
    validate_board(board)
    return [[(r + 1, c + 1, int(board[r][c]), 1)]
            for r in range(N) for c in range(N) if board[r][c] != 0]


def rule_groups():
    """16 grupos de 4 proposições para cada família R1 a R4."""
    families = [clause_cell_has_value, clause_row_has_value,
                clause_col_has_value, clause_block_has_value]
    return [[f(a, b) for a in range(1, N + 1) for b in range(1, N + 1)]
            for f in families]


def build_kb(board):
    clauses = []
    for family in rule_groups():
        for group in family:
            clauses.append(group)
            clauses.extend(_negative_pairs(group))
    return clauses + clause_prefilled(board)


def var_index(r, c, k):
    return (r - 1) * N * N + (c - 1) * N + k


def rule_of(index):
    return "R" + str(index // 112 + 1) if index < 448 else "R5"


def write_cnf(clauses, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"p cnf {N**3} {len(clauses)}\n")
        for cl in clauses:
            f.write(" ".join(str(sign * var_index(r, c, k))
                             for r, c, k, sign in cl) + " 0\n")


if __name__ == "__main__":
    empty = [[0] * 4 for _ in range(4)]
    assert len(build_kb(empty)) == 448
    print("KB: 64 variáveis, 448 cláusulas R1–R4; teste OK.")
