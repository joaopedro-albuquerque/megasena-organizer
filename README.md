# Mega-Sena Organizer

Painel web local em Python para organização combinatória, análise estatística descritiva, fechamentos matemáticos (covering designs), simulação Monte Carlo e conferência de jogos da Mega-Sena.

> **Nota estatística:** cada sorteio da Mega-Sena é um evento independente e equiprovável entre as 50.063.860 combinações possíveis. Este projeto **não promete prever resultados**; seu objetivo é organizar apostas de forma racional para **maximizar cobertura combinatória**, **evitar sobreposição desperdiçada**, **reduzir divisão de prêmios (anti-popularidade)** e **auditar estratégias via simulação**.

## Funcionalidades

1. **Estatísticas & Mapa do Volante (`src/analytics/stats.py`)**
   - Teste Qui-Quadrado ($\chi^2$) de aderência à distribuição uniforme.
   - Mapa de calor no layout real do volante 6×10.
   - Frequência, atraso atual/médio/máximo, distribuição de somas, pares/ímpares, quadrantes, faixa de datas (`01–31`) e matriz de co-ocorrência.
2. **Cobertura por Orçamento (`src/optimizer/covering.py`, `src/optimizer/scoring.py`)**
   - Gera jogos simples de 6 dezenas maximizando dezenas, pares, ternos e quadras únicas cobertas.
   - Controle de sobreposição máxima entre cartões, dezenas fixas/excluídas e filtros opcionais de perfil.
   - **Score Anti-Popularidade:** penaliza excesso de datas (`01–31`), sequências, múltiplos de 5 e padrões visuais no volante para reduzir divisão de prêmios.
   - Comparador de orçamento: apostas simples diversificadas vs. apostas múltiplas (7 a 12 dezenas).
3. **Fechamentos Matemáticos / Desdobramentos (`src/optimizer/covering.py`)**
   - Algoritmo vetorizado de *Greedy Set Cover + Redundancy Pruning* para gerar fechamentos $C(v, 6, t, m)$ (ex.: garantir Quadra se acertar 5 dezenas dentro de um pool de 12).
4. **Simulador & Auditoria (`src/backtest/simulator.py`)**
   - Backtest histórico contra todos os concursos carregados.
   - Simulação Monte Carlo vetorizada (até 100.000 sorteios), incluindo modo de auditoria condicionada para provar garantias de fechamentos.
5. **Conferidor & Meus Jogos (`src/data/storage.py`, `src/manager/checker.py`)**
   - Armazenamento local em SQLite (`data/megasena.db`).
   - Conferência automática contra resultados da base ou digitados manualmente.
   - Exportação em `.txt` (pronto para volante) e `.csv`.

## Como executar

```powershell
# Ativar o ambiente virtual (já configurado em .venv)
.\.venv\Scripts\streamlit.exe run app.py
```

Ou execute o atalho `run_app.bat`.

## Como rodar os testes

```powershell
.\.venv\Scripts\pytest.exe -v
```
