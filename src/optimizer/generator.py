"""Orquestrador de geração de jogos e comparador de estratégias por orçamento."""

from __future__ import annotations

import pandas as pd

from src.constants import (
    DEFAULT_SINGLE_BET_PRICE,
    multiple_bet_combinations,
    multiple_bet_cost,
    win_probabilities,
)
from src.optimizer.covering import (
    CoveringResult,
    evaluate_portfolio_coverage,
    generate_covering_design,
    optimize_diverse_portfolio,
)
from src.optimizer.scoring import (
    ProfileFilterConfig,
    anti_popularity_score,
    profile_typicality_score,
)


def build_games_dataframe(games: list[list[int]]) -> pd.DataFrame:
    """Constrói tabela detalhada com métricas individuais de cada jogo gerado."""
    rows = []
    for idx, g in enumerate(games, start=1):
        nums = sorted(int(x) for x in g)
        evens = sum(1 for n in nums if n % 2 == 0)
        dates = sum(1 for n in nums if n <= 31)
        rows.append(
            {
                "jogo": idx,
                "dezenas": " - ".join(f"{n:02d}" for n in nums),
                "soma": sum(nums),
                "par_impar": f"{evens}P / {6 - evens}I",
                "datas_1_31": dates,
                "score_antipop": anti_popularity_score(nums),
                "score_perfil": profile_typicality_score(nums),
            }
        )
    return pd.DataFrame(rows)


def budget_comparison_table(
    budget: float,
    single_bet_price: float = DEFAULT_SINGLE_BET_PRICE,
) -> pd.DataFrame:
    """
    Compara quantas combinações e probabilidades exatas o orçamento compra
    em apostas simples de 6 dezenas vs. apostas múltiplas (7 a 12 dezenas).
    """
    rows = []
    for k in range(6, 13):
        cost_one = multiple_bet_cost(k, single_bet_price)
        qty = int(budget // cost_one)
        combos_per_bet = multiple_bet_combinations(k)
        total_combos = qty * combos_per_bet
        spent = qty * cost_one
        probs = win_probabilities(k)
        rows.append(
            {
                "dezenas_por_volante": k,
                "custo_unitario_R$": round(cost_one, 2),
                "qtd_volantes": qty,
                "custo_total_R$": round(spent, 2),
                "combinacoes_6_equivalentes": total_combos,
                "chance_sena_por_volante": f"1 em {int(round(probs['sena_1_in'])):,}".replace(",", "."),
                "chance_quadra_por_volante": f"1 em {int(round(probs['quadra_1_in'])):,}".replace(",", "."),
            }
        )
    return pd.DataFrame(rows)


def run_budget_strategy(
    budget: float,
    single_bet_price: float = DEFAULT_SINGLE_BET_PRICE,
    pool: list[int] | None = None,
    fixed_numbers: list[int] | None = None,
    excluded_numbers: list[int] | None = None,
    profile_filter: ProfileFilterConfig | None = None,
    weight_antipop: float = 0.6,
    weight_profile: float = 0.3,
    weight_diversity: float = 1.0,
    max_overlap: int = 2,
    seed: int = 42,
) -> dict:
    """Gera carteira otimizada dado um orçamento em reais."""
    n_games = int(budget // single_bet_price)
    if n_games <= 0:
        raise ValueError(
            f"Orçamento (R$ {budget:.2f}) insuficiente para ao menos 1 aposta simples (R$ {single_bet_price:.2f})."
        )
    games = optimize_diverse_portfolio(
        n_games=n_games,
        pool=pool,
        fixed_numbers=fixed_numbers,
        excluded_numbers=excluded_numbers,
        profile_filter=profile_filter,
        weight_antipop=weight_antipop,
        weight_profile=weight_profile,
        weight_diversity=weight_diversity,
        max_overlap=max_overlap,
        seed=seed,
    )
    return {
        "games": games,
        "df": build_games_dataframe(games),
        "coverage": evaluate_portfolio_coverage(games),
        "total_cost": round(len(games) * single_bet_price, 2),
    }


def run_covering_strategy(
    pool: list[int],
    guarantee_hits: int = 4,
    if_hits: int = 5,
    max_games: int | None = None,
    single_bet_price: float = DEFAULT_SINGLE_BET_PRICE,
    prefer_anti_popularity: bool = True,
    seed: int = 42,
) -> dict:
    """Executa fechamento matemático e retorna jogos + métricas de cobertura e custo."""
    result: CoveringResult = generate_covering_design(
        pool=pool,
        guarantee_hits=guarantee_hits,
        if_hits=if_hits,
        max_games=max_games,
        prefer_anti_popularity=prefer_anti_popularity,
        seed=seed,
    )
    return {
        "covering": result,
        "games": result.games,
        "df": build_games_dataframe(result.games),
        "coverage": evaluate_portfolio_coverage(result.games),
        "total_cost": round(len(result.games) * single_bet_price, 2),
    }
