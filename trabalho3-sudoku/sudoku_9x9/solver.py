"""Extensão 9x9: 729 proposições, 11988 cláusulas hard.

LTNtorch e gradiente automático/Adam do PyTorch e LBM por Metropolis em estados one-hot;
reparo de pistas inspirado em MaxSAT. Não usa backtracking para resolver.
"""
import argparse
import math
import random
import time
from itertools import combinations
from collections import Counter
import numpy as np
import torch
import ltn
from sudoku.ltn_solver import ground_predicate, group_truth, Forall, SatAgg

N=9
A,B=np.triu_indices(N,1)

def group_indices():
    cell=[[(r*9+c)*9+k for k in range(9)] for r in range(9) for c in range(9)]
    row=[[(r*9+c)*9+k for c in range(9)] for r in range(9) for k in range(9)]
    col=[[(r*9+c)*9+k for r in range(9)] for c in range(9) for k in range(9)]
    box=[[(r*9+c)*9+k for r in range(br,br+3) for c in range(bc,bc+3)]
         for br in (0,3,6) for bc in (0,3,6) for k in range(9)]
    return np.array([cell,row,col,box])
G=group_indices()

def validate(board):
    b=np.asarray(board,dtype=int)
    if b.shape!=(9,9) or np.any(b<0) or np.any(b>9):
        raise ValueError('Esperado tabuleiro 9x9 com valores 0..9')
    return b

def build_kb(board):
    b=validate(board)
    clauses=[]
    for group in G.reshape(-1,9):
        clauses.append([int(x)+1 for x in group])
        clauses.extend([-(int(a)+1),-(int(c)+1)] for a,c in combinations(group,2))
    clauses.extend([(r*9+c)*9+int(b[r,c])] for r,c in zip(*np.nonzero(b)))
    return clauses

def violated(board,original):
    state=np.zeros((9,9,9),dtype=bool)
    for r,c in zip(*np.nonzero(board)):
        state[r,c,board[r,c]-1]=True
    x=state.ravel()
    return [cl for cl in build_kb(original)
            if not any((x[abs(lit)-1] if lit>0 else not x[abs(lit)-1]) for lit in cl)]

def count(board,original):
    state=np.eye(9,dtype=int)[np.asarray(board)-1]
    state[np.asarray(board)==0]=0
    n=state.ravel()[G].sum(axis=-1)
    b=np.asarray(original)
    return int(((n==0)+n*(n-1)//2).sum()+((b!=0)&(b!=np.asarray(board))).sum())

def initialize(board,rng):
    b=board.copy()
    for r in range(9):
        missing=[k for k in range(1,10) if k not in b[r]]
        rng.shuffle(missing)
        for c in range(9):
            if b[r,c]==0:
                b[r,c]=missing.pop() if missing else rng.integers(1,10)
    return b

class LTNModel9(torch.nn.Module):
    def __init__(self, z):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(z,dtype=torch.float32))
    def forward(self,r,c,k):
        return torch.sigmoid(self.logits[r.long(),c.long(),k.long()])


def solve_ltn(board,seed=0,steps=1500,lr=.08):
    """LTNtorch com grounding de 729 proposições e gradiente automático."""
    b=validate(board)
    rng=np.random.default_rng(seed)
    start=initialize(b,rng)
    z=rng.normal(-2,.7,(9,9,9))+np.eye(9)[start-1]*2
    mask=np.zeros_like(z)
    for r,c in zip(*np.nonzero(b)):
        mask[r,c,b[r,c]-1]=1
    z+=mask*5-(mask.sum(axis=-1,keepdims=True)-mask)*2
    model=LTNModel9(z)
    mask=torch.tensor(mask,dtype=torch.float32)
    groups=torch.tensor(G)
    predicate=ltn.Predicate(model=model)
    group=ltn.Variable('group9',torch.arange(81),add_batch_dim=False)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    original=torch.tensor(b)
    best=None;trace=[]
    for t in range(steps+1):
        optimizer.zero_grad()
        p=ground_predicate(predicate,(9,9,9))
        truth=group_truth(p.reshape(-1)[groups])
        rules=Forall(group,ltn.LTNObject(truth,['family9','group9'])).value
        sat=SatAgg(*rules.unbind())
        candidate=torch.where(original != 0,original,p.argmax(dim=-1)+1).detach().numpy()
        nv=count(candidate,b)
        if best is None or nv<best[0]:
            best=(nv,candidate.copy())
        if t%25==0 or nv==0 or t==steps:
            trace.append([t,float(sat.detach()),nv])
        if nv==0 or t==steps:
            break
        loss=1-sat+10*(((1-p)*mask)**2).sum()
        loss.backward()
        optimizer.step()
    return dict(board=best[1].tolist(),n_viol=best[0],iters=t,trace=trace)

def solve_lbm(board,seed=0,steps=80000):
    b=validate(board); rng=np.random.default_rng(seed)
    cur=initialize(b,rng)
    free=[(r,c) for r,c in zip(*np.where(b==0))]
    # Energia lambda*violações: grupos row/col/box; R1 e R5 fixas.
    def penalty(values):
        n=np.bincount(values,minlength=10)[1:]
        return int(((n==0)+n*(n-1)//2).sum())
    def group(cell):
        r,c=cell
        return [(0,r),(1,c),(2,(r//3)*3+c//3)]
    def score(g):
        typ,i=g
        if typ==0: vals=cur[i]
        elif typ==1: vals=cur[:,i]
        else: vals=cur[(i//3)*3:(i//3)*3+3,(i%3)*3:(i%3)*3+3].ravel()
        return penalty(vals)
    nv=count(cur,b);best=(nv,cur.copy());trace=[[0,10*nv,nv]]
    byrow={r:[c for c in range(9) if b[r,c]==0] for r in range(9)}
    rowpairs=[(r,a,c) for r,cs in byrow.items() for a,c in combinations(cs,2)]
    t=0
    for t in range(1,steps+1):
        if nv==0 or not free: break
        if rowpairs and rng.random()<.9:
            r,a,c=rowpairs[int(rng.integers(len(rowpairs)))]
            cells=[(r,a),(r,c)]; new=[cur[r,c],cur[r,a]]
        else:
            cells=[free[int(rng.integers(len(free)))]];new=[int(rng.integers(1,10))]
        affected=set(g for cell in cells for g in group(cell))
        old=[cur[cell] for cell in cells]
        prev=sum(score(g) for g in affected)
        for cell,val in zip(cells,new): cur[cell]=val
        delta=sum(score(g) for g in affected)-prev
        tau=15*(.05/15)**(t/steps)
        if delta<=0 or rng.random()<math.exp(-10*delta/tau):
            nv+=delta
            if nv<best[0]: best=(nv,cur.copy())
        else:
            for cell,val in zip(cells,old):cur[cell]=val
        if t%200==0 or nv==0 or t==steps:trace.append([t,10*nv,nv])
    return dict(board=best[1].tolist(),n_viol=best[0],iters=t,trace=trace)

def repair(board,solver,heuristic='degree',seed=0,max_iter=3):
    b=validate(board); orig=b.copy();rng=random.Random(seed);history=[]
    for i in range(max_iter+1):
        r=solver(b,seed=seed+i);s=np.array(r['board']);v=violated(s,b)
        degrees=Counter((abs(l)-1)//9 for cl in v for l in cl)
        candidates=[j for j in degrees if b.flat[j]!=0]
        reset=None
        if v and candidates and i<max_iter:
            if heuristic=='degree':reset=min(candidates,key=lambda j:(-degrees[j],j))
            elif heuristic=='random':reset=rng.choice(sorted(candidates))
            elif heuristic=='greedy':
                def score(j):
                    p=s.copy();q=b.copy();p.flat[j]=q.flat[j]=0
                    return count(p,q),-degrees[j],j
                reset=min(candidates,key=score)
            else:raise ValueError('Heurística inválida')
            b.flat[reset]=0
        history.append(dict(iter=i,n_viol=len(v),reset=divmod(reset,9) if reset is not None else None))
        if not v:break
    return dict(r,history=history,n_viol_original=count(s,orig))

# Exemplo com 63 pistas, retirando duas de cada linha, de uma grade válida.
EXAMPLE=[[(r*3+r//3+c)%9+1 if c not in (r%9,(r+4)%9) else 0
          for c in range(9)] for r in range(9)]
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',choices=['ltn','lbm'],default='lbm')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--repair',choices=['degree','random','greedy'])
    ap.add_argument('--board',help='81 dígitos, 0=vazio')
    args=ap.parse_args()
    board=EXAMPLE if args.board is None else [list(map(int,args.board[i:i+9])) for i in range(0,81,9)]
    if args.board is not None and len(args.board)!=81:ap.error('Forneça exatamente 81 dígitos')
    solve=solve_ltn if args.method=='ltn' else solve_lbm
    t=time.perf_counter()
    result=repair(board,solve,args.repair,args.seed) if args.repair else solve(board,args.seed)
    print('Cláusulas:',len(build_kb(board)))
    for row in result['board']:print(*row)
    print('Violações:',result['n_viol'],'Iterações:',result['iters'],'Tempo:',round(time.perf_counter()-t,4))
    if args.repair:print('Histórico:',result['history'],'Violações contra original:', result['n_viol_original'])
