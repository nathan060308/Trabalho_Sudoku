"""Demonstração individual, independente do benchmark."""
import argparse
import json
from .experiments import run_one, METHODS

def show(b):
    for i,r in enumerate(b):
        if i==2: print('------+------')
        print(' '.join(map(str,r[:2])), '|', ' '.join(map(str,r[2:])))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',choices=METHODS,default='ltn')
    ap.add_argument('--board',default='1000004003000002',help='16 dígitos entre 0 e 4')
    ap.add_argument('--seed',type=int,default=0)
    args=ap.parse_args()
    if len(args.board)!=16 or any(c not in '01234' for c in args.board):
        ap.error('O tabuleiro deve conter exatamente 16 dígitos de 0 a 4.')
    board=[list(map(int,args.board[i:i+4])) for i in range(0,16,4)]
    print('Inicial:'); show(board)
    r=run_one(board,args.method,seed=args.seed)
    print('\nFinal:'); show(json.loads(r['board']))
    print('Original resolvido:',r['solved'],'| Relaxado resolvido:',r['solved_relaxed'])
    print('Violações originais:',r['n_viol'],'| Reparos:',r['n_repairs'])
    print('Iterações:',r['iters'],'| Tempo:',round(r['time'],4),'s')
    tr=r['trace']
    if '+maxsat' in args.method:
        for step in tr:
            print('Reparo',step['iter'],'violações:',step['n_viol'],'reset:',step['reset_cells'])
            print('  Trace início/fim:',step['solver_trace'][0],step['solver_trace'][-1])
    elif tr:
        print('Trace (passo, satisfação/energia, violações):')
        for step in tr[::max(1,len(tr)//8)]: print(step)
        if tr[-1] != tr[::max(1,len(tr)//8)][-1]: print(tr[-1])

if __name__=='__main__':
    main()
