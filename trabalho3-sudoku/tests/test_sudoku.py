import unittest
from itertools import permutations, product
from pathlib import Path
import tempfile
import numpy as np
import torch
import importlib.metadata
from sudoku import kb, ltn_solver as ltn
from sudoku.lbm_solver import LogicalBoltzmannMachine, board_to_state, state_to_board
from sudoku.maxsat_repair import *
from sudoku.experiments import load_benchmark, run_one

EMPTY = [[0]*4 for _ in range(4)]
VALID = [[1,2,3,4],[3,4,1,2],[2,1,4,3],[4,3,2,1]]


def all_solutions():
    """Oráculo independente, utilizado apenas nos testes."""
    target = {1,2,3,4}
    rows = list(permutations(target))
    for g in product(rows, repeat=4):
        if any(set(col) != target for col in zip(*g)):
            continue
        if any({g[r+dr][c+dc] for dr in range(2) for dc in range(2)} != target
               for r in (0,2) for c in (0,2)):
            continue
        yield g


class SudokuTests(unittest.TestCase):
    def test_kb_counts(self):
        self.assertEqual(len(kb.build_kb(EMPTY)), 448)
        self.assertEqual(len(kb.build_kb(VALID)), 464)
        self.assertEqual(len({kb.var_index(r,c,k) for r,c,k in product(range(1,5), repeat=3)}), 64)
        for i in range(4):
            self.assertEqual(sum(len(cl)==4 for cl in kb.build_kb(EMPTY)[112*i:112*(i+1)]), 16)
        self.assertEqual(kb.block_cells(4), [(3,3),(3,4),(4,3),(4,4)])
    def test_independent_oracle(self):
        solutions = list(all_solutions())
        self.assertEqual(len(solutions), 288)
        self.assertTrue(all(count_violations(b, kb.build_kb(EMPTY)) == 0 for b in solutions))
        for board in load_benchmark(Path('data/benchmark.csv')).board:
            self.assertTrue(any(all(board[r][c] in (0,g[r][c]) for r,c in product(range(4),repeat=2)) for g in solutions))
        self.assertGreater(count_violations([[1]*4 for _ in range(4)], kb.build_kb(EMPTY)), 0)
    def test_dimacs(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.cnf'
            kb.write_cnf(kb.build_kb(VALID),p)
            lines=p.read_text().splitlines()
            self.assertEqual(lines[0], 'p cnf 64 464')
            self.assertEqual(len(lines),465)
            self.assertTrue(all(s.endswith(' 0') for s in lines[1:]))
    def test_gradient(self):
        model = ltn.LTNSudoku(7)
        loss = ltn.ltn_loss(model,VALID)
        self.assertTrue(loss.requires_grad)
        loss.backward()
        grad = model.x_tensor.grad.detach().clone()
        self.assertTrue(torch.isfinite(grad).all())
        eps = 1e-2
        for i in (0,2,11,19,31,47,63):
            with torch.no_grad():
                flat = model.x_tensor.view(-1)
                initial = flat[i].item()
                flat[i] = initial + eps
                plus = ltn.ltn_loss(model,VALID).item()
                flat[i] = initial - eps
                minus = ltn.ltn_loss(model,VALID).item()
                flat[i] = initial
            self.assertAlmostEqual(float(grad.view(-1)[i]), (plus-minus)/(2*eps), delta=0.002)

    def test_ltn_library_and_rules(self):
        import ltn as library
        self.assertEqual(importlib.metadata.version('LTNtorch'), '1.0.2')
        self.assertIsInstance(ltn.SatAgg, library.fuzzy_ops.SatAgg)
        model=ltn.LTNSudoku(1)
        ground=ltn.ground_predicate(model)
        self.assertEqual(tuple(ground.shape), (4,4,4))
        rules=ltn.rule_satisfactions(model)
        direct=[ltn.compute_R1(model.x),ltn.compute_R2(model.x),
                ltn.compute_R3(model.x),ltn.compute_R4(model.x_block)]
        self.assertTrue(torch.allclose(torch.stack(rules),torch.stack(direct)))
        # A grade booleana válida satisfaz R1–R4; outra não.
        good=torch.nn.functional.one_hot(torch.tensor(VALID)-1,4).float()
        bad=torch.nn.functional.one_hot(torch.zeros((4,4),dtype=torch.long),4).float()
        for fn in (ltn.compute_R1,ltn.compute_R2,ltn.compute_R3,ltn.compute_R4):
            self.assertAlmostEqual(float(fn(good)),1)
        self.assertLess(float(ltn.compute_R2(bad)),1)

    def test_ltn_clues(self):
        r=ltn.solve(VALID, max_iter=1)
        self.assertEqual(r['board'],VALID)
        self.assertTrue(r['converged'])
        self.assertEqual(r['n_viol'],0)
    def test_ltn_partial_demo(self):
        board=[[0,1,0,4],[2,4,3,0],[1,0,4,3],[0,3,0,2]]
        r=ltn.solve(board,max_iter=450,lr=.08,seed=0)
        self.assertTrue(r['converged'])
        self.assertGreater(r['iters'],0)
        self.assertEqual(count_violations(r['board'],kb.build_kb(board)),0)

    def test_ltn_hybrid_repair(self):
        board=[[0,2,0,0],[1,3,0,2],[3,4,2,1],[2,1,0,0]]
        r=run_one(board,'ltn+maxsat-random',seed=0)
        self.assertTrue(r['solved_relaxed'])
        self.assertGreaterEqual(r['n_repairs'],1)
        self.assertEqual(r['n_viol_relaxed'],0)

    def test_lbm_energy_and_sampler(self):
        machine=LogicalBoltzmannMachine(kb.build_kb(VALID))
        x=board_to_state(VALID,noise=0)
        self.assertEqual(machine.energy(x),0)
        self.assertEqual(machine.n_violations(x),0)
        x[0]^=1
        self.assertGreater(machine.energy(x),0)
        self.assertAlmostEqual(machine.energy(x),machine.lam*machine.n_violations(x))
        best,energy,trace=machine.sample(x,n_steps=300,rng=np.random.default_rng(5))
        self.assertAlmostEqual(machine.energy(best),energy)
        self.assertLessEqual(energy,machine.energy(x))
    def test_lbm_empty(self):
        machine=LogicalBoltzmannMachine(kb.build_kb(EMPTY))
        r=machine.solve(EMPTY,n_steps=20000,seed=1)
        self.assertEqual(r['n_viol'], count_violations(r['board'], machine.clauses))
        self.assertEqual(r['n_viol'],0)
    def test_repair_all_heuristics(self):
        board=[row[:] for row in VALID];board[0][1]=1
        for h in ('degree','random','greedy'):
            def solver(b):
                return LogicalBoltzmannMachine(kb.build_kb(b)).solve(b, n_steps=1500,seed=2)
            r=repair(board,solver,heuristic=h,max_iter=5,verbose=False)
            self.assertTrue(r['solved'])
            self.assertGreaterEqual(r['n_repairs'],1)
            self.assertEqual(r['n_viol_hard'],0)
            self.assertGreater(r['n_viol_original'],0)
            self.assertEqual(board[0][1],1) # não modifica entrada
    def test_experiment(self):
        b=load_benchmark(Path('data/benchmark.csv')).iloc[0].board
        r=run_one(b,'lbm',seed=0)
        self.assertEqual(r['n_viol'],sum(r[f'R{i}'] for i in range(1,6)))
        self.assertTrue(r['solved'])


if __name__=='__main__':
    unittest.main()
