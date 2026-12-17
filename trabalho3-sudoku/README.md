# Trabalho 3 — Sudoku 4×4 com LTN, LBM e MaxSAT

Fundamentos de IA — ICOMP/UFAM | Prof. Edjard Mota | 2026

**Equipe:** Heitor Oliveira Rocha; Lorenzo Augusto da Costa Freitas; John Kennedy de Almeida Castro; Victor Silva Veras de Souza; Nathan Vinicius de Andrade Maciel  
**Repositório:** https://github.com/nathan060308/Trabalho_Sudoku

Implementação do template original: KB proposicional R1–R5, LTN fuzzy por Adam, LBM por simulated annealing e três heurísticas de reparo. O LTN usa diretamente PyTorch e LTNtorch 1.0.2: grounding de predicado, operações fuzzy, quantificação, SatAgg e gradiente automático por Adam. O bônus 9×9 também usa LTNtorch. Não existe `_grader.py` no ZIP recebido; há testes próprios independentes.

## Instalação (Windows PowerShell)

Abra o terminal na raiz do repositório, que contém este README e `requirements.txt`:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No terminal integrado do VS Code com MSYS2 ou Git Bash (Windows):

```bash
py -3 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe -m unittest discover -s tests -v
```

No Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

Os comandos abaixo consideram o ambiente virtual ativo. No Windows você pode executar `.\.venv\Scripts\python.exe` no lugar de `python` sem precisar ativar o ambiente. No MSYS2/Git Bash, use `./.venv/Scripts/python.exe` no lugar de `python`.

## Compatibilidade

Testado em Python 3.12 com PyTorch 2.5.1+cpu e LTNtorch 1.0.2 e, no Windows (MSYS), em Python 3.15.2 com PyTorch 2.15.0 e LTNtorch 1.0.2. Os 15 testes passaram em ambos os ambientes. Os tempos das tabelas foram medidos no primeiro ambiente.

## Demonstração rápida

```bash
python -m sudoku.kb
python -m sudoku.demo --method ltn
python -m sudoku.demo --method lbm
python -m sudoku.demo --method ltn+maxsat-degree
python -m sudoku.demo --method ltn+maxsat-random
python -m sudoku.demo --method lbm+maxsat-greedy
```

Forneça 16 dígitos em `--board`, usando 0 para vazios. Exemplo:
```bash
python -m sudoku.demo --method lbm --board 0000000000000000
```

## Reprodução dos experimentos

```bash
python -m sudoku.generate_benchmark
python -m sudoku.experiments --benchmark data/benchmark.csv --out results/paired.csv --methods ltn lbm --seeds 0 1 2
python -m sudoku.experiments --benchmark data/benchmark.csv --out results/repair.csv --methods ltn+maxsat-degree ltn+maxsat-random ltn+maxsat-greedy lbm+maxsat-degree lbm+maxsat-random lbm+maxsat-greedy --seed 0
python -m sudoku.compare
```

Os parâmetros padrão são 450 passos LTN, dois reinícios LBM de 5.000 propostas, três reparos e limite de 120 s. Os CSV e JSON já foram gerados e incluem os dados brutos, métricas, comparação pareada, três sementes, matriz de concordância, rastros completos e teste adicional de geração vazia.

## Resultados (semente 0, dez instâncias por dificuldade)

Sucesso significa satisfazer inclusive as pistas originais. Em métodos com reparo, a taxa após relaxar pistas pode ser maior. A análise discute essa diferença.

| Método | Fácil | Médio | Difícil | Total/30 | Tempo médio (s) | Violações médias | Reparos médios |
|---|---:|---:|---:|---:|---:|---:|---:|
| LTN | 9/10 | 10/10 | 4/10 | 23/30 | 0.2658 | 1.333 | 0.000 |
| LBM | 10/10 | 10/10 | 10/10 | 30/30 | 0.0152 | 0.000 | 0.000 |
| LTN + MaxSAT (degree) | 9/10 | 10/10 | 6/10 | 25/30 | 0.5896 | 0.167 | 0.267 |
| LTN + MaxSAT (random) | 10/10 | 10/10 | 7/10 | 27/30 | 0.4867 | 0.100 | 0.267 |
| LTN + MaxSAT (greedy) | 9/10 | 10/10 | 6/10 | 25/30 | 0.5428 | 0.167 | 0.267 |
| LBM + MaxSAT (degree) | 10/10 | 10/10 | 10/10 | 30/30 | 0.0287 | 0.000 | 0.000 |
| LBM + MaxSAT (random) | 10/10 | 10/10 | 10/10 | 30/30 | 0.0283 | 0.000 | 0.000 |
| LBM + MaxSAT (greedy) | 10/10 | 10/10 | 10/10 | 30/30 | 0.0300 | 0.000 | 0.000 |

Em 90 execuções por método (3 sementes), LTN resolveu 72/90 e LBM resolveu 90/90. Os valores de tempo dependem do equipamento. Consulte `docs/ANALISE.md` para todos os dados e discussão.

## Bônus 9×9

```bash
python -m sudoku_9x9.solver --method ltn
python -m sudoku_9x9.solver --method lbm
python -m sudoku_9x9.solver --method lbm --repair degree
```

A extensão experimental utiliza 729 variáveis e 11.988 cláusulas R1–R4, mais as pistas, e contém LTN, LBM e reparo. O exemplo com 63 pistas foi resolvido pelos dois métodos. Não foram realizados experimentos extensivos de 9×9.

## Estrutura

- `sudoku/kb.py`: cláusulas e exportação DIMACS.
- `sudoku/ltn_solver.py`: grau fuzzy, satisfação, perda e Adam.
- `sudoku/lbm_solver.py`: energia, propostas e annealing.
- `sudoku/maxsat_repair.py`: três heurísticas e rastros.
- `sudoku/experiments.py`, `generate_benchmark.py`, `compare.py`: protocolo.
- `sudoku/demo.py`: demonstração individual.
- `sudoku_9x9/`: extensão bônus.
- `tests/`: testes independentes.
- `data/`: seis exemplos originais e benchmark com 30 instâncias.
- `results/`: resultados reais já executados.
- `docs/ANALISE.md`: análise crítica e rastros; consulte os autores designados de cada seção.
- `docs/relatorio.pdf`: relatório bônus de cinco páginas, com autores e e-mails institucionais.

