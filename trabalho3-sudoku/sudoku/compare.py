"""Reproduz as tabelas da comparação pareada e os experimentos adicionais."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .experiments import run_one
from .kb import build_kb
from .lbm_solver import LogicalBoltzmannMachine


def compare(directory=Path('results')):
    p=pd.read_csv(directory/'paired.csv')
    a=p[p.method=='ltn'].set_index(['board_idx','seed'])
    b=p[p.method=='lbm'].set_index(['board_idx','seed'])
    rows=[]
    for idx in a.index:
        x,y=a.loc[idx],b.loc[idx]
        diff=int(np.sum(np.array(json.loads(x.board))!=np.array(json.loads(y.board))))
        rows.append(dict(board_idx=idx[0],seed=idx[1],difficulty=x.difficulty,
                         cells_different=diff,ltn_solved=x.solved,lbm_solved=y.solved,
                         ltn_time=x.time,lbm_time=y.time))
    comp=pd.DataFrame(rows)
    comp.to_csv(directory/'comparison.csv',index=False)
    concordance=pd.crosstab(comp.ltn_solved,comp.lbm_solved).reindex(index=[True,False],columns=[True,False],fill_value=0)
    concordance.to_csv(directory/'concordance.csv')
    stability=p.groupby(['method','board_idx']).agg(
        time_variance=('time','var'),violation_variance=('n_viol','var'),
        distinct_boards=('board','nunique')).reset_index()
    stability.to_csv(directory/'stability.csv',index=False)
    p.loc[~p.solved].groupby('method')[['R1','R2','R3','R4','R5']].sum().reindex(['ltn','lbm'],fill_value=0).to_csv(directory/'error_patterns.csv')
    empty=[[0]*4 for _ in range(4)]
    generation=[]
    for seed in range(3):
        res=LogicalBoltzmannMachine(build_kb(empty)).solve(empty,n_steps=5000,n_restarts=2,seed=seed)
        generation.append(dict(seed=seed,board=res['board'],n_viol=res['n_viol'],
                               energy=res['energy'],iters=res['iters']))
    (directory/'empty.json').write_text(json.dumps(generation,indent=2),encoding='utf-8')
    bad=[[1,1,3,4],[3,4,1,2],[2,1,4,3],[4,3,2,1]]
    extra=[run_one(bad,'lbm+maxsat-'+h,seed=2,max_repairs=5,lbm_steps=1500)
           for h in ('degree','random','greedy')]
    (directory/'inconsistent.json').write_text(json.dumps(extra,indent=2),encoding='utf-8')
    print('Tabelas, geração do vazio e teste inconsistente gravados em',directory)

if __name__=='__main__':
    compare()
