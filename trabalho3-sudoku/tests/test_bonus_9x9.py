import unittest
import numpy as np
from sudoku_9x9.solver import build_kb, count, solve_ltn, solve_lbm, EXAMPLE
class BonusTests(unittest.TestCase):
    def test_kb(self):
        self.assertEqual(len(build_kb(np.zeros((9,9),dtype=int))),11988)
        self.assertEqual(len(build_kb(EXAMPLE)),12051)
    def test_ltn(self):
        result=solve_ltn(EXAMPLE,steps=200,seed=0)
        self.assertEqual(count(np.array(result['board']),EXAMPLE),0)
    def test_lbm(self):
        result=solve_lbm(EXAMPLE,steps=4000,seed=0)
        self.assertEqual(count(np.array(result['board']),EXAMPLE),0)
