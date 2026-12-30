"""Testes unitários para análises estatísticas, otimização combinatória, simulador e conferidor."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics.stats import (
    chi_square_uniformity_test,
    cooccurrence_matrix,
    draw_profile_metrics,
    number_statistics,
    summary_report,
)
from src.backtest.simulator import backtest_against_history, monte_carlo_simulation
from src.data.fetcher import generate_demo_dataset, parse_dataframe
from src.data.storage import MegaSenaStorage
from src.manager.checker import check_games_against_draw, export_games_csv, export_games_txt
from src.optimizer.covering import (
    evaluate_portfolio_coverage,
    generate_covering_design,
    optimize_diverse_portfolio,
)
from src.optimizer.generator import budget_comparison_table, run_budget_strategy, run_covering_strategy
from src.optimizer.scoring import (
    ProfileFilterConfig,
    anti_popularity_score,
    passes_profile_filter,
    profile_typicality_score,
)


def test_storage_and_demo_dataset(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    storage = MegaSenaStorage(db_path)
    demo = generate_demo_dataset(n_draws=120, seed=7)
    written = storage.upsert_draws(demo)
    assert written == 120

    df = storage.get_draws_df()
    assert len(df) == 120
    summary = storage.get_draw_summary()
    assert summary["total"] == 120
    assert summary["ultimo"] == 120

    set_id = storage.save_game_set(
        nome="Teste Bolão",
        estrategia="cobertura",
        games=[[5, 14, 27, 38, 49, 58], [3, 19, 24, 36, 44, 55]],
        custo_estimado=10.0,
    )
    sets = storage.list_game_sets()
    assert len(sets) == 1
    assert sets[0]["qtd_jogos"] == 2
    saved_games = storage.get_games_by_set(set_id)
    assert saved_games[0]["dezenas"] == [5, 14, 27, 38, 49, 58]


def test_analytics_chi_square_and_stats() -> None:
    demo = generate_demo_dataset(n_draws=600, seed=42)
    df = pd.DataFrame(demo)

    report = summary_report(df)
    assert report["n_draws"] == 600
    assert len(report["number_stats"]) == 60
    assert report["heatmap"].shape == (6, 10)
    assert 0.0 <= report["chi_square"]["p_value"] <= 1.0
    assert report["chi_square"]["is_uniform_5pct"] is True

    # Teste qui-quadrado claramente enviesado deve rejeitar uniformidade
    skewed = np.array([500] + [10] * 59)
    res_skewed = chi_square_uniformity_test(skewed)
    assert res_skewed["is_uniform_5pct"] is False
    assert res_skewed["p_value"] < 0.001

    cooc, top_pairs = cooccurrence_matrix(df)
    assert cooc.shape == (60, 60)
    assert len(top_pairs) == 25


def test_scoring_antipop_and_profile() -> None:
    obvious_seq = [1, 2, 3, 4, 5, 6]
    multiples_5 = [5, 10, 15, 20, 25, 30]
    balanced_spread = [7, 19, 28, 36, 43, 58]

    assert anti_popularity_score(obvious_seq) < 35.0
    assert anti_popularity_score(multiples_5) < 40.0
    assert anti_popularity_score(balanced_spread) > 85.0
    assert profile_typicality_score(balanced_spread) > profile_typicality_score(obvious_seq)

    cfg = ProfileFilterConfig(enabled=True)
    assert passes_profile_filter(balanced_spread, cfg) is True
    assert passes_profile_filter(obvious_seq, cfg) is False


def test_covering_design_exact_guarantee() -> None:
    # Fechamento C(10, 6, t=4, m=5): garante >= 4 acertos se acertar 5 entre as 10 dezenas
    pool = [4, 11, 17, 23, 29, 34, 41, 46, 52, 59]
    res = generate_covering_design(pool=pool, guarantee_hits=4, if_hits=5, seed=42)

    assert res.exact_guarantee is True
    assert res.coverage_pct == 100.0
    assert len(res.games) > 0

    # Verificação exaustiva independente de TODOS os C(10, 5) = 252 cenários!
    game_sets = [set(g) for g in res.games]
    for scenario in itertools.combinations(pool, 5):
        scen_set = set(scenario)
        best = max(len(scen_set & gs) for gs in game_sets)
        assert best >= 4


def test_diverse_portfolio_and_budget_strategy() -> None:
    out = run_budget_strategy(
        budget=60.0,
        single_bet_price=5.0,
        fixed_numbers=[37],
        excluded_numbers=[1, 2, 3],
        profile_filter=ProfileFilterConfig(enabled=True),
        max_overlap=2,
        seed=99,
    )
    games = out["games"]
    assert len(games) == 12
    assert out["total_cost"] == 60.0
    for g in games:
        assert len(g) == 6
        assert 37 in g
        assert not ({1, 2, 3} & set(g))

    cov = evaluate_portfolio_coverage(games)
    assert cov["unique_numbers"] >= 35
    assert cov["quad_efficiency_pct"] >= 95.0

    comp_df = budget_comparison_table(100.0, 5.0)
    assert len(comp_df) == 7
    assert int(comp_df.loc[comp_df["dezenas_por_volante"] == 6, "qtd_volantes"].iloc[0]) == 20


def test_backtest_monte_carlo_and_checker() -> None:
    demo = generate_demo_dataset(n_draws=200, seed=10)
    df = pd.DataFrame(demo)

    pool = [6, 13, 21, 28, 35, 42, 48, 53, 57, 60]
    cov_out = run_covering_strategy(pool=pool, guarantee_hits=4, if_hits=5, seed=42)
    games = cov_out["games"]

    bt = backtest_against_history(games, df, single_bet_price=5.0)
    assert bt["n_draws"] == 200
    assert bt["n_games"] == len(games)

    # Monte Carlo condicionado a 5 acertos no pool deve dar 100% de quadra ou mais!
    mc = monte_carlo_simulation(
        games=games,
        n_simulations=1000,
        seed=7,
        conditioned_pool=pool,
        conditioned_hits_in_pool=5,
    )
    assert mc["prob_quadra_or_more_pct"] == 100.0

    # Conferidor contra um jogo exato da lista deve apontar SENA
    check_df = check_games_against_draw(games, games[0])
    assert int(check_df.iloc[0]["acertos"]) == 6
    assert check_df.iloc[0]["faixa"] == "SENA"

    txt = export_games_txt(games)
    csv = export_games_csv(games)
    assert "Jogo 001:" in txt
    assert "d1,d2,d3,d4,d5,d6" in csv


def test_parse_caixa_like_dataframe() -> None:
    raw_df = pd.DataFrame(
        [
            ["Mega-Sena", None, None, None, None, None, None, None, None, None],
            ["Concurso", "Data do Sorteio", "Bola1", "Bola2", "Bola3", "Bola4", "Bola5", "Bola6", "Ganhadores 4 acertos", "Rateio 4 acertos"],
            [2800, "10/12/2024", 4, 15, 22, 33, 47, 59, 3210, "R$ 1.123,45"],
        ]
    )
    records = parse_dataframe(raw_df, source="caixa_teste")
    assert len(records) == 1
    assert records[0]["concurso"] == 2800
    assert records[0]["d6"] == 59
    assert records[0]["premio_quadra"] == 1123.45

