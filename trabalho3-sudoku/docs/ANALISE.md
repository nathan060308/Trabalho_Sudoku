# Análise crítica — Trabalho 3: Sudoku 4×4 em NeSy AI

**Equipe (3–6 integrantes):** Heitor Oliveira Rocha; Lorenzo Augusto da Costa Freitas; John Kennedy de Almeida Castro; Victor Silva Veras de Souza; Nathan Vinicius de Andrade Maciel  
**Repositório:** https://github.com/nathan060308/Trabalho_Sudoku
**Disciplina:** Fundamentos de IA — ICOMP/UFAM  
**Professor:** Edjard Mota

> A equipe distribuiu as seções entre os cinco autores designados para a versão final, conforme os nomes indicados nos títulos.

## 1. Contexto e abordagens — autor designado: Lorenzo Augusto da Costa Freitas

O Sudoku pode ser formulado como um problema de satisfação de restrições, no qual uma resposta precisa respeitar simultaneamente relações entre células, linhas, colunas, blocos e pistas. É possível descrever cada proposição por uma variável que indica a presença de certo valor em determinada célula. Em vez de enumerar às cegas as 4^16 possibilidades de tabuleiros preenchidos, as regras tornam explícito o que diferencia uma atribuição correta de uma incorreta. Os métodos estudados utilizam essas restrições como conhecimento disponível e não como rótulos supervisionados de um conjunto de exemplos. Assim, o mesmo problema permite comparar mecanismos diferentes de raciocínio neuro-simbólico.

A KB é uma lista de cláusulas CNF. Cada literal é uma tupla (r, c, k, sinal), com índices iniciando em um. Para cada grupo de quatro variáveis, a presença de pelo menos um valor é representada por uma disjunção positiva; a parte de exclusividade contém seis cláusulas negativas binárias, uma por par distinto. R1 agrupa por célula; R2 por linha e número; R3 por coluna e número; R4 por bloco e número. Cada família tem 16 grupos e sete cláusulas por grupo, resultando em 112 cláusulas. A soma das quatro famílias é 448, enquanto R5 acrescenta uma cláusula unitária por pista. As 64 proposições têm mapeamento bijetivo para inteiros de 1 a 64. Isso viabiliza exportar a KB para DIMACS sem alterar as regras.

O LTN associa a cada proposição um grau de verdade obtido pela sigmoide de um logit treinável. Na implementação, a lógica fuzzy usa OR probabilístico para expressar existência, NOT como complemento, AND produto para expressar exclusão dos pares e agregação p-mean-error de ordem dois. O resultado de cada família é um grau de satisfação, e a satisfação global agrega as quatro famílias. A perda é 1 menos essa satisfação, acrescida de dez vezes a soma dos erros quadráticos das pistas. O otimizador torch.optim.Adam ajusta os logits pelo gradiente automático da perda (loss.backward()), sem recorrer a um tabuleiro resposta. A leitura discreta utiliza argmax e preserva as pistas ativas. O predicado x(r,c,k) é efetivamente um ltn.Predicate associado ao módulo PyTorch. As disjunções, conjunções e negações usam OrProbSum, AndProd e NotStandard de ltn.fuzzy_ops. A quantificação universal usa ltn.Quantifier com AggregPMeanError(p=2), e a satisfação global usa ltn.fuzzy_ops.SatAgg. A distribuição correta é LTNtorch 1.0.2 (importada como ltn); a execução foi validada com PyTorch 2.5.1+cpu. As quantificações de existência sobre o domínio finito são expressas pelas disjunções das quatro possibilidades, exatamente como as cláusulas positivas da KB.

O LBM transforma cada cláusula em um termo de energia, produto dos complementos de seus literais. Para variáveis booleanas uma cláusula satisfeita contribui zero; uma cláusula violada contribui um. A energia é dez vezes o número de cláusulas violadas. A distribuição de Boltzmann proporcional a exp(-E) atribui maior probabilidade a configurações de menor energia. A inferência usa simulated annealing: propõe mudanças simétricas, aceita melhorias e aceita pioras com probabilidade exp(-ΔE/τ). A temperatura decresce geometricamente. O amostrador geral permite alterações em bits; na rotina solve, o espaço de busca é restringido a atribuições one-hot que preservam pistas ativas, com mudanças de valor e trocas de células. Essa escolha garante R1 e R5 dentro da busca e altera a dinâmica, mas mantém a energia da KB completa. O LBM é generativo porque amostra configurações do domínio em vez de apenas classificar uma entrada. Neste trabalho implementamos a energia lógica especificada, sem treinamento de pesos de um RBM com unidades ocultas.

O terceiro componente é o reparo inspirado em MaxSAT, que trabalha simbolicamente com cláusulas violadas. R1 a R4 permanecem obrigatórias. As pistas ativas R5 são tratadas como cláusulas relaxáveis. A heurística degree conta a participação das células; random sorteia entre candidatas; greedy simula o reset de cada candidata e avalia o número de violações após a remoção daquela pista. O algoritmo chama novamente o solucionador, mantendo as pistas não relaxadas e usando uma nova semente a cada tentativa. Trata-se de uma aproximação heurística do problema MaxSAT, não de um algoritmo exato de otimização global.

## 2. Resultados — autor designado: Heitor Oliveira Rocha

### Protocolo e interpretação

O benchmark contém 30 instâncias consistentes, geradas com semente 2026 a partir de grades válidas permutadas: dez fáceis com dez pistas, dez médias com sete pistas e dez difíceis com quatro pistas. Não usamos a grade geradora como entrada dos solucionadores. O teste independente de satisfação enumera as 288 grades válidas de Sudoku 4×4 somente para confirmar a consistência das instâncias. Isso também permite verificar que as 448 cláusulas aceitam todas as grades válidas. O rótulo de dificuldade mede a quantidade de pistas, não uma avaliação humana de técnicas de Sudoku, nem exige solução única. Os seis tabuleiros do professor permanecem disponíveis em um CSV separado.

Para comparar LTN e LBM, foram executadas as sementes 0, 1 e 2 em cada uma das 30 instâncias, totalizando 90 execuções por solucionador. A comparação das três heurísticas combinadas com os dois solucionadores usa semente 0, totalizando mais 180 execuções. Logo, há 360 execuções experimentais principais. O LTN usa limite de 450 atualizações, taxa de aprendizado 0,08 e peso das pistas 10. O LBM usa até dois reinícios de 5.000 propostas cada, temperatura de 15 até 0,05 e energia com peso 10. O reparo permite até três iterações de relaxamento após a primeira chamada. O limite de tempo por execução é de 120 segundos; os limites de passos foram atingidos antes dele nos casos de não convergência.

As métricas incluem a taxa de solução original, a taxa de solução relaxada, o tempo decorrido em segundos, as iterações computacionais, o número de cláusulas violadas e o número de pistas removidas. Contamos como sucesso original apenas um tabuleiro que satisfaz R1–R5 originais. O sucesso relaxado admite pistas removidas, mas ainda exige todas as regras estruturais. Essa distinção é fundamental: uma grade que altera uma pista inicial pode ser um Sudoku válido e, simultaneamente, não resolver a instância oferecida. As tabelas abaixo adotam a semente 0 para todos os métodos; os dados das três sementes são discutidos na seção 3.1. O tempo inclui construção de estruturas, busca e registro dos rastros, e varia de acordo com o computador. Uma iteração de Adam e uma proposta de Metropolis não representam a mesma quantidade de trabalho, portanto o tempo é mais comparável que a contagem bruta de iterações.

### 2.1 Tabuleiros fáceis (10)

| Método | Resolvidos originais | Taxa | Resolvidos relaxados | Tempo médio (s) | Iterações médias | Violações originais médias | Reparos médios |
|---|---:|---:|---:|---:|---:|---:|---:|
| LTN | 9/10 | 90% | 9/10 | 0.2192 | 72.8 | 0.40 | 0.00 |
| LBM | 10/10 | 100% | 10/10 | 0.0103 | 296.3 | 0.00 | 0.00 |
| LTN + MaxSAT (degree) | 9/10 | 90% | 10/10 | 0.4627 | 127.2 | 0.10 | 0.20 |
| LTN + MaxSAT (random) | 10/10 | 100% | 10/10 | 0.4208 | 168.0 | 0.00 | 0.30 |
| LTN + MaxSAT (greedy) | 9/10 | 90% | 10/10 | 0.2777 | 127.2 | 0.10 | 0.20 |
| LBM + MaxSAT (degree) | 10/10 | 100% | 10/10 | 0.0169 | 296.3 | 0.00 | 0.00 |
| LBM + MaxSAT (random) | 10/10 | 100% | 10/10 | 0.0117 | 296.3 | 0.00 | 0.00 |
| LBM + MaxSAT (greedy) | 10/10 | 100% | 10/10 | 0.0213 | 296.3 | 0.00 | 0.00 |

### 2.2 Tabuleiros médios (10)

| Método | Resolvidos originais | Taxa | Resolvidos relaxados | Tempo médio (s) | Iterações médias | Violações originais médias | Reparos médios |
|---|---:|---:|---:|---:|---:|---:|---:|
| LTN | 10/10 | 100% | 10/10 | 0.1105 | 62.4 | 0.00 | 0.00 |
| LBM | 10/10 | 100% | 10/10 | 0.0153 | 786.1 | 0.00 | 0.00 |
| LTN + MaxSAT (degree) | 10/10 | 100% | 10/10 | 0.1708 | 62.4 | 0.00 | 0.00 |
| LTN + MaxSAT (random) | 10/10 | 100% | 10/10 | 0.1553 | 62.4 | 0.00 | 0.00 |
| LTN + MaxSAT (greedy) | 10/10 | 100% | 10/10 | 0.2029 | 62.4 | 0.00 | 0.00 |
| LBM + MaxSAT (degree) | 10/10 | 100% | 10/10 | 0.0298 | 786.1 | 0.00 | 0.00 |
| LBM + MaxSAT (random) | 10/10 | 100% | 10/10 | 0.0408 | 786.1 | 0.00 | 0.00 |
| LBM + MaxSAT (greedy) | 10/10 | 100% | 10/10 | 0.0178 | 786.1 | 0.00 | 0.00 |

### 2.3 Tabuleiros difíceis (10)

| Método | Resolvidos originais | Taxa | Resolvidos relaxados | Tempo médio (s) | Iterações médias | Violações originais médias | Reparos médios |
|---|---:|---:|---:|---:|---:|---:|---:|
| LTN | 4/10 | 40% | 4/10 | 0.4678 | 298.9 | 3.60 | 0.00 |
| LBM | 10/10 | 100% | 10/10 | 0.0201 | 1157.2 | 0.00 | 0.00 |
| LTN + MaxSAT (degree) | 6/10 | 60% | 10/10 | 1.1353 | 401.2 | 0.40 | 0.60 |
| LTN + MaxSAT (random) | 7/10 | 70% | 10/10 | 0.8841 | 351.2 | 0.30 | 0.50 |
| LTN + MaxSAT (greedy) | 6/10 | 60% | 10/10 | 1.1478 | 401.2 | 0.40 | 0.60 |
| LBM + MaxSAT (degree) | 10/10 | 100% | 10/10 | 0.0395 | 1157.2 | 0.00 | 0.00 |
| LBM + MaxSAT (random) | 10/10 | 100% | 10/10 | 0.0325 | 1157.2 | 0.00 | 0.00 |
| LBM + MaxSAT (greedy) | 10/10 | 100% | 10/10 | 0.0508 | 1157.2 | 0.00 | 0.00 |

### 2.4 Heurísticas do MaxSAT

| Solver + heurística | Sucesso original (30) | Sucesso relaxado (30) | Reparos médios | Tempo médio (s) |
|---|---:|---:|---:|---:|
| LTN + MaxSAT (degree) | 25 | 30 | 0.2667 | 0.5896 |
| LTN + MaxSAT (random) | 27 | 30 | 0.2667 | 0.4867 |
| LTN + MaxSAT (greedy) | 25 | 30 | 0.2667 | 0.5428 |
| LBM + MaxSAT (degree) | 30 | 30 | 0.0000 | 0.0287 |
| LBM + MaxSAT (random) | 30 | 30 | 0.0000 | 0.0283 |
| LBM + MaxSAT (greedy) | 30 | 30 | 0.0000 | 0.0300 |

Na semente 0, o LTN puro resolveu 23 das 30 instâncias. A combinação com degree e greedy aumentou o sucesso original para 25; random aumentou para 27. As três chegaram a 30 soluções relaxadas, mas em parte dos casos a resposta alterou pistas originais. A melhor política neste conjunto, tomando como critério sucesso original, foi random. Isso não comprova superioridade geral, porque temos poucas instâncias, uma semente para reparo e poucas situações em que as heurísticas realmente são chamadas. Como o LBM puro resolveu todas as entradas válidas no benchmark, seus três métodos híbridos não precisaram resetar nenhuma pista. Comparar apenas os tempos das três versões do LBM seria comparar sobretudo o custo da mesma busca estocástica e pequenas variações no ambiente.

Para investigar reparos em uma entrada necessariamente inconsistente, foi utilizado um caso adicional com todas as células preenchidas, mas duas pistas iguais na primeira linha. Degree e greedy chegaram a uma grade estruturalmente válida removendo uma pista; random, com a mesma semente 2 e orçamento de cinco resets, terminou com violações remanescentes. Esse caso não entra nas taxas da tabela principal. Ele demonstra que a escolha de quais cláusulas relaxar pode mudar muito o resultado e que remover pistas aleatoriamente pode consumir o orçamento sem remover a contradição decisiva. Os dados completos estão em results/inconsistent.json.

## 3. Discussão — autor designado: Nathan Vinicius de Andrade Maciel

### 3.1 Comparação direta LTN × LBM

**1. Solução idêntica?** A tabela indica quantas das 16 células diferem no par de tabuleiros, sempre com a mesma entrada e a mesma semente. Zero significa igualdade do tabuleiro final; valores maiores não representam necessariamente erro, pois algumas instâncias admitem mais de uma solução. As colunas representam as três sementes usadas. Na semente 0, 20 pares foram idênticos; nas 90 comparações, 59 pares foram idênticos e 31 diferentes. Desses 90 pares, 72 tiveram ambas as respostas válidas; 13 desses pares válidos divergiram entre si, o que demonstra a possibilidade de soluções alternativas.

| Tabuleiro | Dificuldade | Semente 0 | Semente 1 | Semente 2 |
|---:|---|---:|---:|---:|
| 1 | fácil | 0 | 0 | 0 |
| 2 | fácil | 0 | 0 | 0 |
| 3 | fácil | 0 | 0 | 0 |
| 4 | fácil | 5 | 4 | 0 |
| 5 | fácil | 0 | 2 | 0 |
| 6 | fácil | 0 | 0 | 0 |
| 7 | fácil | 0 | 0 | 0 |
| 8 | fácil | 0 | 0 | 0 |
| 9 | fácil | 0 | 0 | 0 |
| 10 | fácil | 0 | 0 | 0 |
| 11 | médio | 0 | 0 | 0 |
| 12 | médio | 0 | 0 | 0 |
| 13 | médio | 0 | 0 | 0 |
| 14 | médio | 4 | 4 | 4 |
| 15 | médio | 0 | 0 | 0 |
| 16 | médio | 0 | 0 | 0 |
| 17 | médio | 4 | 4 | 0 |
| 18 | médio | 0 | 0 | 0 |
| 19 | médio | 0 | 0 | 0 |
| 20 | médio | 0 | 0 | 0 |
| 21 | difícil | 4 | 0 | 2 |
| 22 | difícil | 2 | 0 | 4 |
| 23 | difícil | 0 | 7 | 7 |
| 24 | difícil | 0 | 4 | 4 |
| 25 | difícil | 5 | 11 | 4 |
| 26 | difícil | 4 | 0 | 9 |
| 27 | difícil | 6 | 0 | 6 |
| 28 | difícil | 0 | 4 | 4 |
| 29 | difícil | 8 | 4 | 5 |
| 30 | difícil | 10 | 10 | 6 |

**2. Qual convergiu primeiro?** As médias para as três sementes estão abaixo. Para casos não resolvidos, o tempo é até encerrar a busca, não um tempo de convergência. O LBM teve menor tempo médio geral e foi mais rápido nos 90 pares medidos. O número médio de iterações do LBM é maior porque suas propostas são relativamente baratas: o cálculo de diferença de energia utiliza apenas as cláusulas afetadas por um movimento. O LTN calcula gradientes e atualiza todos os logits. No conjunto difícil, os fracassos do LTN também aumentam a média, pois frequentemente consomem o orçamento completo. Na dificuldade média os dois tiveram a mesma taxa de solução, mas o tempo médio do LTN foi maior. Os tempos medidos incluem também custos da biblioteca PyTorch/LTNtorch, inclusive a criação do otimizador na primeira chamada; não devem ser interpretados como comparação isolada de complexidade assintótica.

| Método | Dificuldade | Resolvidos/30 | Tempo médio (s) | Iterações médias | Violações médias |
|---|---|---:|---:|---:|---:|
| LBM | fácil | 30/30 | 0.00939 | 333.9 | 0.000 |
| LBM | difícil | 30/30 | 0.02159 | 1267.5 | 0.000 |
| LBM | médio | 30/30 | 0.01356 | 759.3 | 0.000 |
| LTN | fácil | 27/30 | 0.14820 | 72.4 | 0.467 |
| LTN | difícil | 15/30 | 0.43550 | 271.6 | 2.733 |
| LTN | médio | 30/30 | 0.09078 | 54.8 | 0.000 |

**3. Estabilidade.** Calculamos a variância amostral (divisor n−1) do tempo e das violações residuais separadamente para cada tabuleiro nas três sementes. Depois calculamos a média das 30 variâncias de cada método. Também contamos quantos tabuleiros tiveram mais de uma saída distinta. O LTN pode variar ao partir de logits aleatórios e seguir trajetórias de otimização diferentes. O LBM amostra de forma estocástica, portanto não é esperado que produza a mesma grade sempre. No benchmark, a variação de soluções do LBM não implicou violações residuais, enquanto a variação do LTN incluiu resultados inválidos. Isso distingue estabilidade da validade e estabilidade da identidade da resposta.

| Método | Média das variâncias de tempo (s²) | Média das variâncias de violações | Tabuleiros com saída variável |
|---|---:|---:|---:|
| LBM | 0.00004359 | 0.0000 | 9/30 |
| LTN | 0.04970690 | 3.0667 | 15/30 |

**4. Qualidade.** A matriz de concordância considera validade em relação à KB original, não igualdade numérica dos tabuleiros. Cada par corresponde a uma entrada e semente. Todas as respostas do LBM foram válidas; 72 das 90 respostas do LTN foram válidas. Assim, quando ambos resolvem, ambas as grades passam pelo mesmo critério de validade. Nos 18 pares de fracasso do LTN, o LBM resolveu a instância. A matriz não implica que o LBM seja infalível em outras entradas, pois o experimento usa instâncias consistentes pequenas e orçamentos específicos.

| LTN \ LBM | Resolveu | Não resolveu |
|---|---:|---:|
| Resolveu | 72 | 0 |
| Não resolveu | 18 | 0 |

Na semente 0 isoladamente, os valores correspondentes são 23, 0, 7 e 0. A taxa de concordância sobre validade nas três sementes é 80%. Não há fracasso simultâneo nessa amostra.

**5. Padrão de erro.** Contamos as violações de cada família em todas as saídas inválidas das 90 execuções de cada solucionador. O total de violações de LTN foi maior em R2, seguido de R3 e R4. R1 e R5 tiveram zero violações no tabuleiro extraído porque a decodificação impõe um número por célula e preserva as pistas ativas. Isso não significa que todo predicado contínuo de R1 seja perfeitamente satisfeito durante o treinamento. No LBM, a ausência de violações no benchmark impede caracterizar um padrão de falha desse mecanismo. As regras de linha, coluna e bloco competem durante o ajuste de logits: aumentar a verdade de uma proposição pode melhorar uma relação e piorar outra, por isso soluções locais inválidas são possíveis. Os valores abaixo são contagens de cláusulas, e não de células; um número repetido pode provocar várias violações.

| Método | R1 | R2 | R3 | R4 | R5 |
|---|---:|---:|---:|---:|---:|
| LTN | 0 | 44 | 34 | 18 | 0 |
| LBM | 0 | 0 | 0 | 0 | 0 |

### 3.2 Discussão geral

O LTN é particularmente interessante quando precisamos combinar relações lógicas com parâmetros contínuos e informações incertas. A satisfação oferece um sinal graduado: uma configuração ainda não completamente correta pode ter qualidade de satisfação superior à anterior. Além disso, Adam pode atualizar muitas proposições simultaneamente. Nos tabuleiros médios do experimento, o LTN obteve 30 soluções em 30 tentativas, igualando o LBM em validade. Sua vantagem é conceitual para integração com representações neurais diferenciáveis. Entretanto, um valor elevado de satisfação não garante que o argmax seja uma atribuição válida. A otimização suave pode alcançar mínimos locais, e diferentes logits podem competir por uma mesma linha ou bloco. Por esse motivo, a validação simbólica é necessária mesmo quando a perda diminui.

O LBM foi melhor na taxa geral, sobretudo nos tabuleiros com quatro pistas, e obteve menor tempo médio. Uma explicação plausível é que suas propostas discretas avaliam diretamente a energia das cláusulas, enquanto o LTN precisa passar de valores contínuos a valores discretos. A temperatura permite escapar de estados locais aceitando algumas mudanças que aumentam a energia. A nossa inicialização do LBM tenta construir permutações por linha sem resolver colunas e blocos previamente, e a busca preserva as pistas ativas e a propriedade one-hot. Esses artifícios exploram a estrutura conhecida, favorecendo o desempenho do amostrador nesta tarefa. Uma avaliação adicional deveria equalizar estratégias de inicialização e investigar se a diferença continua em outros tamanhos, em entradas inconsistentes e em orçamentos de tempo diferentes.

O reparo inspirado em MaxSAT atua em um nível distinto: analisa os fatos e as regras, não apenas a qualidade numérica dos parâmetros. Random teve maior sucesso original para o LTN em nossa amostra, mas degree e greedy foram mais eficientes no exemplo contraditório adicional. Degree favorece células com maior participação em cláusulas violadas e tem custo de contagem relativamente baixo. Greedy faz uma avaliação adicional por candidato, simulando o reset, e pode evitar escolhas ruins que a contagem isolada não detectaria. Porém um reset que reduz violações imediatas não garante que a próxima execução do solucionador encontre uma solução. Random é uma baseline útil para verificar se a informação simbólica de grau ou de redução imediata realmente oferece benefício. O número médio de reparos das três heurísticas do LTN foi baixo porque muitas instâncias convergiram sem reparo. Não há evidência suficiente para generalizar o ranking entre heurísticas.

O LTN mais se beneficiou do reparo neste protocolo. As três combinações resolveram estruturalmente todas as instâncias após relaxamento, em contraste com as 23 originais resolvidas na semente 0. Contudo, o relaxamento não deveria ser confundido com uma estratégia de resolver corretamente um tabuleiro consistente a qualquer custo. Remover uma pista legítima pode descaracterizar a entrada. Por isso é relevante apresentar o número de cláusulas R5 originais violadas e, em aplicações reais, uma política poderia preferir reiniciar o solucionador antes de relaxar qualquer pista. Uma abordagem de MaxSAT exata também poderia buscar um conjunto de pistas removidas globalmente mínimo; este trabalho usa as três heurísticas solicitadas e não promete essa otimalidade.

O LBM gerou três soluções a partir de um tabuleiro totalmente vazio usando as sementes 0, 1 e 2, todas com energia zero. As grades foram distintas e respeitaram as regras estruturais. Isso evidencia o caráter generativo do modelo: não existe uma grade alvo para comparar por erro supervisionado, e a energia lógica define quais estados são desejáveis. O objetivo não exige que a distribuição final seja uniforme sobre as 288 soluções possíveis. O annealing é um procedimento aproximado de otimização/amostragem e seus resultados dependem das propostas, da temperatura, da inicialização e do orçamento. O arquivo results/empty.json guarda as três grades e as iterações de geração.

Existem limitações relevantes. O benchmark é pequeno, construído com permutações de grades válidas e classificados por número de pistas; ele pode não representar dificuldades humanas ou casos adversariais. A comparação de tempos depende da máquina e não controla ruído de sistema operacional. O LTN usa a API LTNtorch com semânticas fuzzy produto, disjunção probabilística e p-mean-error; outras escolhas de operadores e hiperparâmetros podem modificar as taxas e os tempos. A energia do LBM é a versão lógica definida pelo enunciado e não uma RBM completa aprendida em dados. A heurística de reset avalia o estado proposto e as cláusulas atuais, não uma solução global. Por fim, as sementes comuns tornam a comparação pareada reprodutível, mas não fazem dois mecanismos de natureza distinta percorrerem as mesmas configurações internas. As conclusões são, portanto, restritas aos dados e parâmetros observados.

## 4. Trace de resolução — autor designado: Victor Silva Veras de Souza

Os três casos abaixo vêm diretamente dos arquivos de rastros do benchmark, semente 0. Coordenadas do reset começam em 1. A satisfação fuzzy (SatAgg) e as violações discretas são conceitos diferentes; o rastro de cada chamada está completo em results/repair_traces.json (uma entrada por atualização), enquanto os quadros a seguir apresentam pontos de verificação do início, meio e término de todas as chamadas de reparo. O número de violações MaxSAT corresponde à KB ativa naquela iteração.

### Caso 1 — tabuleiro 4 / LTN + MaxSAT (random)

Tabuleiro inicial:

```text
0 2 0 0
1 3 0 2
3 4 2 1
2 1 0 0
```

| Iteração MaxSAT | Trace LTN (passo, sat, violações) | Violações KB ativa | Famílias violadas | Células resetadas |
|---:|---|---:|---|---|
| 0 | (0, 0.37748, 18); (225, 0.81331, 6); (450, 0.81483, 6) | 4 | R2: 4 | (2, 4) |
| 1 | (0, 0.36098, 25); (225, 0.81340, 6); (450, 0.81486, 6) | 6 | R2: 2, R3: 2, R4: 2 | (1, 2) |
| 2 | (0, 0.31106, 43); (225, 0.81186, 6); (450, 0.81370, 6) | 4 | R3: 4 | (3, 3) |
| 3 | (0, 0.31975, 18); (26, 0.58183, 14); (52, 0.72424, 0) | 0 | nenhuma | nenhuma |

Tabuleiro final:

```text
4 2 1 3
1 3 4 2
3 4 2 1
2 1 3 4
```

Reparos: 3; violações contra a KB ativa: 0; contra a original: 0. Solução original: sim.

### Caso 2 — tabuleiro 21 / LTN + MaxSAT (degree)

Tabuleiro inicial:

```text
0 0 0 4
1 0 0 0
0 2 0 0
0 0 4 0
```

| Iteração MaxSAT | Trace LTN (passo, sat, violações) | Violações KB ativa | Famílias violadas | Células resetadas |
|---:|---|---:|---|---|
| 0 | (0, 0.22181, 35); (225, 0.80404, 6); (450, 0.80554, 6) | 4 | R2: 4 | (3, 2) |
| 1 | (0, 0.23812, 41); (225, 0.79255, 4); (450, 0.79421, 8) | 4 | R2: 4 | (4, 3) |
| 2 | (0, 0.19475, 46); (46, 0.53282, 16); (91, 0.72530, 0) | 0 | nenhuma | nenhuma |

Tabuleiro final:

```text
3 2 1 4
1 4 2 3
4 1 3 2
2 3 4 1
```

Reparos: 2; violações contra a KB ativa: 0; contra a original: 1. Solução original: não.

### Caso 3 — tabuleiro 30 / LTN + MaxSAT (greedy)

Tabuleiro inicial:

```text
0 0 1 0
0 0 4 0
1 0 0 4
0 0 0 0
```

| Iteração MaxSAT | Trace LTN (passo, sat, violações) | Violações KB ativa | Famílias violadas | Células resetadas |
|---:|---|---:|---|---|
| 0 | (0, 0.23050, 26); (225, 0.81292, 6); (450, 0.81475, 6) | 6 | R2: 2, R3: 2, R4: 2 | (2, 3) |
| 1 | (0, 0.24614, 32); (34, 0.53126, 17); (68, 0.67494, 0) | 0 | nenhuma | nenhuma |

Tabuleiro final:

```text
3 4 1 2
2 1 4 3
1 2 3 4
4 3 2 1
```

Reparos: 1; violações contra a KB ativa: 0; contra a original: 0. Solução original: sim.

A primeira situação mostra que, mesmo após relaxar pistas, a saída pode por acaso satisfazer todas as pistas originais. A segunda mostra a diferença entre resolver as regras estruturais e manter as pistas fornecidas: o resultado relaxado não é contabilizado como resolução original. Por fim, a última mostra uma recuperação com apenas um reset. Os três rastros incluem todas as chamadas, inclusive as que falharam antes da convergência, evitando a seleção apenas do último tabuleiro.

## 5. Validação e referências — autor designado: John Kennedy de Almeida Castro

Os 15 testes unitários passaram em Python 3.12/PyTorch 2.5.1+cpu e também em Windows com Python 3.15.2/PyTorch 2.15.0 e LTNtorch 1.0.2. Os testes abrangem: contagem de cláusulas e índices, oráculo independente de 288 grades, exportação DIMACS, conferência do gradiente automático por diferenças finitas, teste da biblioteca LTNtorch e de R1–R4, resolução LTN parcial e híbrida, preservação de pistas, energia e amostragem LBM, geração sem pistas, execução das três heurísticas em Sudoku inconsistente, integração com métricas e três verificações do bônus 9×9. A pasta sudoku_9x9 contém a adaptação experimental das três técnicas para 729 variáveis e 11.988 cláusulas estruturais. Os testes de LTN e LBM 9×9 resolvem um exemplo com 63 pistas. Não foi avaliado extensivamente em tabuleiros 9×9 difíceis e não há garantia de convergência. A extensão permanece separada da implementação principal, como exigido pelo bônus.

Referências de base, conforme enunciado e material fornecido pelo professor:

- Mota, E. Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT. ICOMP/UFAM, 2026.
- Material `docs/teoria.md` e `docs/neurosymbolic_resumo.md`, fornecido com o template.
- Badreddine et al. (2022). Logic Tensor Networks. Artificial Intelligence, 303.
- Hinton (2002). Training Products of Experts by Minimizing Contrastive Divergence. Neural Computation.
- Morris (1993). The Breakout Method. AAAI; Dechter (2003). Constraint Processing. Morgan Kaufmann.
- Selman, Kautz e Cohen (1994). Noise Strategies for Local Search. AAAI; Cai e Lei (2020). Tailored Local Search for SATLike. AAAI.
- Documentação oficial de LTNtorch: https://logictensornetworks.github.io/LTNtorch/ (predicados, conectivos, quantificação e SatAgg).
- ChatGPT (OpenAI), consulta e apoio à implementação e redação, dezembro de 2026.

