"""Backtesting histórico e simulação Monte Carlo vetorizada para conjuntos de jogos."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.analytics.stats import extract_draws_matrix
from src.constants import DEFAULT_SINGLE_BET_PRICE, DRAW_SIZE, MAX_NUMBER


def _games_to_binary_matrix(games: Sequence[Sequence[int]]) -> np.ndarray:
    mat = np.zeros((len(games), MAX_NUMBER), dtype=np.int16)
    for idx, g in enumerate(games):
        for n in g:
            mat[idx, int(n) - 1] = 1
    return mat


def _draws_to_binary_matrix(draws: np.ndarray) -> np.ndarray:
    mat = np.zeros((len(draws), MAX_NUMBER), dtype=np.int16)
    rows = np.repeat(np.arange(len(draws)), DRAW_SIZE)
    cols = draws.reshape(-1) - 1
    mat[rows, cols] = 1
    return mat


def backtest_against_history(
    games: Sequence[Sequence[int]],
    draws_df: pd.DataFrame,
    single_bet_price: float = DEFAULT_SINGLE_BET_PRICE,
) -> dict:
    """
    Testa um conjunto de jogos contra todos os concursos históricos carregados.
    Mostra hits por faixa (3, 4, 5, 6), melhor acerto por concurso e ROI histórico ilustrativo.
    """
    if not games or draws_df.empty:
        return {
            "n_draws": 0,
            "n_games": len(games),
            "hits_counts": {3: 0, 4: 0, 5: 0, 6: 0},
            "draws_with_prize": 0,
            "total_cost": 0.0,
            "estimated_return": 0.0,
            "roi_pct": 0.0,
            "best_hits_df": pd.DataFrame(),
        }

    draws_mat = extract_draws_matrix(draws_df)
    g_bin = _games_to_binary_matrix(games)
    d_bin = _draws_to_binary_matrix(draws_mat)

    # hits[draw_idx, game_idx] = quantidade de acertos (0..6)
    hits = d_bin @ g_bin.T

    count_3 = int(np.sum(hits == 3))
    count_4 = int(np.sum(hits == 4))
    count_5 = int(np.sum(hits == 5))
    count_6 = int(np.sum(hits == 6))

    draws_with_prize = int(np.sum(np.any(hits >= 4, axis=1)))

    # Retorno estimado usando os rateios reais da base (ou valores médios típicos se zerados)
    p4_arr = draws_df.get("premio_quadra", pd.Series(np.zeros(len(draws_df)))).to_numpy(dtype=float)
    p5_arr = draws_df.get("premio_quina", pd.Series(np.zeros(len(draws_df)))).to_numpy(dtype=float)
    p6_arr = draws_df.get("premio_sena", pd.Series(np.zeros(len(draws_df)))).to_numpy(dtype=float)

    p4_eff = np.where(p4_arr > 0, p4_arr, 950.0)
    p5_eff = np.where(p5_arr > 0, p5_arr, 45_000.0)
    p6_eff = np.where(p6_arr > 0, p6_arr, 25_000_000.0)

    ret_4 = float(np.sum(np.sum(hits == 4, axis=1) * p4_eff))
    ret_5 = float(np.sum(np.sum(hits == 5, axis=1) * p5_eff))
    ret_6 = float(np.sum(np.sum(hits == 6, axis=1) * p6_eff))
    total_return = ret_4 + ret_5 + ret_6

    n_draws = len(draws_df)
    total_cost = n_draws * len(games) * single_bet_price
    roi_pct = ((total_return - total_cost) / total_cost * 100.0) if total_cost > 0 else 0.0

    # Tabela dos concursos em que houve pelo menos Quadra
    prize_rows = np.where(np.any(hits >= 4, axis=1))[0]
    best_records = []
    for r_idx in prize_rows:
        row_hits = hits[r_idx]
        max_h = int(row_hits.max())
        best_records.append(
            {
                "concurso": int(draws_df.iloc[r_idx]["concurso"]),
                "data": str(draws_df.iloc[r_idx]["data"]),
                "sorteio": " - ".join(f"{int(x):02d}" for x in draws_mat[r_idx]),
                "melhor_acerto": max_h,
                "quadras": int(np.sum(row_hits == 4)),
                "quinas": int(np.sum(row_hits == 5)),
                "senas": int(np.sum(row_hits == 6)),
            }
        )

    best_df = pd.DataFrame(best_records)
    if not best_df.empty:
        best_df = best_df.sort_values(["melhor_acerto", "concurso"], ascending=[False, False])

    return {
        "n_draws": n_draws,
        "n_games": len(games),
        "hits_counts": {3: count_3, 4: count_4, 5: count_5, 6: count_6},
        "draws_with_prize": draws_with_prize,
        "total_cost": round(total_cost, 2),
        "estimated_return": round(total_return, 2),
        "roi_pct": round(roi_pct, 2),
        "best_hits_df": best_df,
    }


def monte_carlo_simulation(
    games: Sequence[Sequence[int]],
    n_simulations: int = 20_000,
    seed: int = 123,
    conditioned_pool: Sequence[int] | None = None,
    conditioned_hits_in_pool: int | None = None,
) -> dict:
    """
    Executa simulação de Monte Carlo com `n_simulations` sorteios equiprováveis.

    Se `conditioned_pool` e `conditioned_hits_in_pool` (m) forem informados,
    simula sorteios em que exatamente `m` dezenas caem dentro do pool — ideal
    para auditar empiricamente a garantia de um fechamento!
    """
    if not games or n_simulations <= 0:
        return {"n_simulations": 0, "hit_distribution": {}, "prize_rate_pct": 0.0}

    rng = np.random.default_rng(seed)
    g_bin = _games_to_binary_matrix(games)

    batch_size = 5_000
    max_hits_per_sim = np.zeros(n_simulations, dtype=np.int16)
    total_counts = {3: 0, 4: 0, 5: 0, 6: 0}

    pool_arr = np.array(sorted(set(int(x) for x in conditioned_pool)), dtype=int) if conditioned_pool else None
    outside_arr = (
        np.array([x for x in range(1, MAX_NUMBER + 1) if x not in set(pool_arr)], dtype=int)
        if pool_arr is not None
        else None
    )

    for start in range(0, n_simulations, batch_size):
        end = min(start + batch_size, n_simulations)
        b = end - start

        if pool_arr is not None and conditioned_hits_in_pool is not None:
            m = int(conditioned_hits_in_pool)
            rem = DRAW_SIZE - m
            draws_batch = np.empty((b, DRAW_SIZE), dtype=int)
            for i in range(b):
                in_pick = rng.choice(pool_arr, size=m, replace=False)
                if rem > 0:
                    out_pick = rng.choice(outside_arr, size=rem, replace=False)
                    draws_batch[i] = np.concatenate([in_pick, out_pick])
                else:
                    draws_batch[i] = in_pick
        else:
            # Gera sorteios uniformes sem reposição de forma vetorizada via argpartition
            rand_keys = rng.random((b, MAX_NUMBER))
            draws_batch = np.argpartition(rand_keys, DRAW_SIZE, axis=1)[:, :DRAW_SIZE] + 1

        d_bin = _draws_to_binary_matrix(draws_batch)
        hits = d_bin @ g_bin.T
        max_hits_per_sim[start:end] = hits.max(axis=1)

        for k in (3, 4, 5, 6):
            total_counts[k] += int(np.sum(hits == k))

    dist = {k: int(np.sum(max_hits_per_sim == k)) for k in range(0, 7)}
    at_least_4 = int(np.sum(max_hits_per_sim >= 4))
    at_least_5 = int(np.sum(max_hits_per_sim >= 5))
    exact_6 = int(np.sum(max_hits_per_sim == 6))

    return {
        "n_simulations": n_simulations,
        "n_games": len(games),
        "max_hit_distribution": dist,
        "total_ticket_hits": total_counts,
        "sim_at_least_quadra": at_least_4,
        "sim_at_least_quina": at_least_5,
        "sim_sena": exact_6,
        "prob_quadra_or_more_pct": round(at_least_4 / n_simulations * 100.0, 4),
        "prob_quina_or_more_pct": round(at_least_5 / n_simulations * 100.0, 4),
        "prob_sena_pct": round(exact_6 / n_simulations * 100.0, 5),
        "conditioned": pool_arr is not None and conditioned_hits_in_pool is not None,
    }
