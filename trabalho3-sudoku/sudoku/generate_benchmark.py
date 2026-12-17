"""Gera 30 instâncias consistentes, com semente fixa e dificuldade por pistas."""
import csv
import random
from pathlib import Path


def generate(path, seed=2026):
    rng = random.Random(seed)
    base = [[(r*2+r//2+c)%4+1 for c in range(4)] for r in range(4)]
    seen = set()
    rows = []
    for difficulty, clues in [('easy', 10), ('medium', 7), ('hard', 4)]:
        while sum(row[-1] == difficulty for row in rows) < 10:
            digits = rng.sample(range(1, 5), 4)
            order = lambda: [2*g+i for g in rng.sample(range(2),2) for i in rng.sample(range(2),2)]
            rr, cc = order(), order()
            solution = [digits[base[r][c]-1] for r in rr for c in cc]
            keep = set(rng.sample(range(16), clues))
            board = tuple(solution[i] if i in keep else 0 for i in range(16))
            if board not in seen:
                seen.add(board)
                rows.append([*board, difficulty])
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows(rows)


if __name__ == '__main__':
    generate(Path('data/benchmark.csv'))
