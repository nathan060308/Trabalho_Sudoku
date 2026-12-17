"""Executa benchmark pareado, exporta resultados e rastros em CSV/JSON."""
from __future__ import annotations
import argparse
import csv
import json
import time
from pathlib import Path
from collections import Counter
import pandas as pd
from .kb import build_kb, validate_board, rule_of
from .ltn_solver import solve as solve_ltn
from .lbm_solver import LogicalBoltzmannMachine
from .maxsat_repair import repair, violated_clauses

METHODS = ['ltn', 'lbm'] + [f'{m}+maxsat-{h}' for m in ('ltn','lbm')
                            for h in ('degree','random','greedy')]


def load_benchmark(path):
    entries = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for i, row in enumerate(csv.reader(f)):
            if not row:
                continue
            if len(row) != 17 or row[-1] not in ('easy','medium','hard'):
                raise ValueError(f'Linha {i+1}: esperados 16 inteiros e dificuldade.')
            board = [list(map(int, row[j:j+4])) for j in range(0,16,4)]
            validate_board(board)
            entries.append({'board':board,'difficulty':row[-1]})
    return pd.DataFrame(entries)


def run_one(board, method, timeout=120.0, seed=0, ltn_steps=450, lbm_steps=5000,
            max_repairs=3):
    if method in ('ltn+maxsat','lbm+maxsat'):
        method += '-degree'
    if method not in METHODS:
        raise ValueError(f'Método desconhecido: {method}')
    start = time.perf_counter()
    calls = 0
    def invoke(b):
        nonlocal calls
        current_seed = seed + calls
        calls += 1
        remaining = max(0, timeout - (time.perf_counter()-start))
        if method.startswith('ltn'):
            return solve_ltn(b, max_iter=ltn_steps, lr=.08, seed=current_seed, timeout=remaining)
        return LogicalBoltzmannMachine(build_kb(b)).solve(
            b, n_restarts=2, n_steps=lbm_steps, seed=current_seed, timeout=remaining)

    if '+maxsat' in method:
        r = repair(board, invoke, heuristic=method.split('-')[-1],
                   max_iter=max_repairs, seed=seed, verbose=False)
        proposal, history, repairs = r['board'], r['history'], r['n_repairs']
        active_nv = r['n_viol']
    else:
        r = invoke(board)
        proposal, history, repairs = r['board'], [], 0
        active_nv = r['n_viol']
    violations = violated_clauses(proposal, build_kb(board))
    rules = Counter(rule_of(v) for v in violations)
    return dict(method=method, seed=seed, solved=not violations,
                solved_relaxed=active_nv==0, time=time.perf_counter()-start,
                iters=r['iters'], n_viol=len(violations),
                n_viol_relaxed=active_nv, n_repairs=repairs, calls=calls,
                **{f'R{i}':rules[f'R{i}'] for i in range(1,6)},
                board=json.dumps(proposal), initial=json.dumps(board),
                trace=history or r.get('trace',[]))


def summarize(df):
    return df.groupby(['method','difficulty']).agg(
        n=('solved','size'), solved=('solved','sum'),
        rate=('solved','mean'), relaxed_rate=('solved_relaxed','mean'),
        mean_time=('time','mean'), mean_iters=('iters','mean'),
        mean_viol=('n_viol','mean'), mean_repairs=('n_repairs','mean')).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--timeout', type=float, default=120)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--ltn-steps', type=int, default=450)
    ap.add_argument('--lbm-steps', type=int, default=5000)
    ap.add_argument('--max-repairs', type=int, default=3)
    args = ap.parse_args()
    rows, traces = [], []
    bench = load_benchmark(args.benchmark)
    for seed in args.seeds or [args.seed]:
        for i, row in bench.iterrows():
            for m in args.methods:
                result = run_one(row.board, m, args.timeout, seed, args.ltn_steps,
                                 args.lbm_steps, args.max_repairs)
                result.update(board_idx=int(i)+1, difficulty=row.difficulty)
                traces.append(dict(board_idx=int(i)+1, seed=seed, method=result['method'],
                                   initial=row.board, final=json.loads(result['board']),
                                   trace=result.pop('trace')))
                rows.append(result)
            print(f'Semente {seed}, tabuleiro {i+1}/{len(bench)}', flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out,index=False)
    summarize(df).to_csv(args.out.with_name(args.out.stem+'_summary.csv'))
    args.out.with_name(args.out.stem+'_traces.json').write_text(json.dumps(traces,indent=2), encoding='utf-8')
    print(summarize(df).to_string())


if __name__ == '__main__':
    main()
