"""Análises estatísticas descritivas, teste qui-quadrado e mapa do volante."""

from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import pandas as pd

from src.constants import (
    DRAW_SIZE,
    FIBONACCI,
    FRAME_NUMBERS,
    MAX_NUMBER,
    MIN_NUMBER,
    PRIMES,
    volante_position,
)

BALL_COLS = ["d1", "d2", "d3", "d4", "d5", "d6"]


def _regularized_gamma_q(a: float, x: float) -> float:
    """Função gama incompleta superior regularizada Q(a, x) para p-valor do qui-quadrado."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        # Série para P(a, x) e retorna 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))

    # Fração contínua de Lentz para Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q))


def chi_square_uniformity_test(counts: np.ndarray) -> dict[str, float | bool | int]:
    """Teste Qui-Quadrado de aderência à distribuição uniforme das 60 dezenas."""
    total = float(np.sum(counts))
    k = len(counts)
    if total == 0 or k < 2:
        return {"chi2": 0.0, "df": max(0, k - 1), "p_value": 1.0, "expected": 0.0, "is_uniform_5pct": True}

    expected = total / k
    chi2 = float(np.sum(((counts - expected) ** 2) / expected))
    df = k - 1
    p_value = _regularized_gamma_q(df / 2.0, chi2 / 2.0)
    return {
        "chi2": round(chi2, 4),
        "df": df,
        "p_value": round(p_value, 6),
        "expected": round(expected, 2),
        "is_uniform_5pct": p_value >= 0.05,
    }


def extract_draws_matrix(df: pd.DataFrame) -> np.ndarray:
    """Retorna matriz (N, 6) com as dezenas sorteadas."""
    if df.empty:
        return np.empty((0, DRAW_SIZE), dtype=int)
    return df[BALL_COLS].to_numpy(dtype=int)


def number_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Frequência absoluta, relativa, atraso atual, atraso médio e máximo de cada dezena (1..60)."""
    matrix = extract_draws_matrix(df)
    n_draws = len(matrix)
    counts = np.zeros(MAX_NUMBER, dtype=int)
    last_seen = np.full(MAX_NUMBER, -1, dtype=int)
    max_gap = np.zeros(MAX_NUMBER, dtype=int)
    gap_sum = np.zeros(MAX_NUMBER, dtype=int)
    gap_count = np.zeros(MAX_NUMBER, dtype=int)

    for draw_idx, row in enumerate(matrix):
        for num in row:
            i = int(num) - 1
            counts[i] += 1
            if last_seen[i] >= 0:
                gap = draw_idx - last_seen[i] - 1
                if gap > max_gap[i]:
                    max_gap[i] = gap
                gap_sum[i] += gap
                gap_count[i] += 1
            last_seen[i] = draw_idx

    expected = (n_draws * DRAW_SIZE) / MAX_NUMBER if n_draws > 0 else 0.0
    rows = []
    for num in range(MIN_NUMBER, MAX_NUMBER + 1):
        i = num - 1
        current_delay = (n_draws - 1 - last_seen[i]) if last_seen[i] >= 0 else n_draws
        if current_delay > max_gap[i]:
            max_gap[i] = current_delay
        avg_gap = (gap_sum[i] / gap_count[i]) if gap_count[i] > 0 else float(current_delay)
        row_idx, col_idx, quad = volante_position(num)
        rows.append(
            {
                "dezena": num,
                "frequencia": int(counts[i]),
                "percentual": round((counts[i] / n_draws * 100.0), 2) if n_draws > 0 else 0.0,
                "desvio_esperado": round(counts[i] - expected, 2),
                "atraso_atual": int(current_delay),
                "atraso_medio": round(avg_gap, 2),
                "atraso_maximo": int(max_gap[i]),
                "linha": row_idx + 1,
                "coluna": col_idx + 1,
                "quadrante": quad,
                "par": num % 2 == 0,
                "primo": num in PRIMES,
            }
        )
    return pd.DataFrame(rows)


def count_consecutive_pairs(numbers: list[int] | np.ndarray) -> int:
    """Conta quantos pares de números consecutivos existem em um jogo ordenado."""
    sorted_nums = sorted(int(x) for x in numbers)
    return sum(1 for a, b in zip(sorted_nums, sorted_nums[1:]) if b - a == 1)


def draw_profile_metrics(numbers: list[int] | tuple[int, ...] | np.ndarray) -> dict[str, int | float]:
    """Calcula métricas estruturais de uma combinação de 6 dezenas."""
    nums = sorted(int(x) for x in numbers)
    evens = sum(1 for n in nums if n % 2 == 0)
    odds = len(nums) - evens
    primes = sum(1 for n in nums if n in PRIMES)
    fibs = sum(1 for n in nums if n in FIBONACCI)
    frame = sum(1 for n in nums if n in FRAME_NUMBERS)
    low_1_30 = sum(1 for n in nums if n <= 30)
    dates_1_31 = sum(1 for n in nums if n <= 31)

    rows_hit = set()
    cols_hit = set()
    quads_hit = set()
    for n in nums:
        r, c, q = volante_position(n)
        rows_hit.add(r)
        cols_hit.add(c)
        quads_hit.add(q)

    return {
        "soma": sum(nums),
        "pares": evens,
        "impares": odds,
        "primos": primes,
        "fibonacci": fibs,
        "moldura": frame,
        "baixos_1_30": low_1_30,
        "datas_1_31": dates_1_31,
        "consecutivos": count_consecutive_pairs(nums),
        "linhas_ocupadas": len(rows_hit),
        "colunas_ocupadas": len(cols_hit),
        "quadrantes_ocupados": len(quads_hit),
        "amplitude": nums[-1] - nums[0],
    }


def historical_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Computa métricas estruturais para todos os concursos históricos."""
    matrix = extract_draws_matrix(df)
    if len(matrix) == 0:
        return pd.DataFrame()
    records = []
    concursos = df["concurso"].to_numpy()
    for concurso, row in zip(concursos, matrix):
        metrics = draw_profile_metrics(row)
        metrics["concurso"] = int(concurso)
        records.append(metrics)
    return pd.DataFrame(records)


def volante_heatmap_matrix(df: pd.DataFrame) -> np.ndarray:
    """Retorna matriz 6x10 com a frequência histórica no layout físico do volante."""
    stats = number_statistics(df)
    grid = np.zeros((6, 10), dtype=int)
    for _, row in stats.iterrows():
        grid[int(row["linha"]) - 1, int(row["coluna"]) - 1] = int(row["frequencia"])
    return grid


def cooccurrence_matrix(df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Calcula a matriz 60x60 de co-ocorrência e o top pares mais frequentes."""
    matrix = extract_draws_matrix(df)
    cooc = np.zeros((MAX_NUMBER, MAX_NUMBER), dtype=int)
    pair_counter: Counter[tuple[int, int]] = Counter()

    for row in matrix:
        sorted_row = sorted(int(x) for x in row)
        for a, b in itertools.combinations(sorted_row, 2):
            cooc[a - 1, b - 1] += 1
            cooc[b - 1, a - 1] += 1
            pair_counter[(a, b)] += 1

    top_pairs = pd.DataFrame(
        [
            {"par": f"{a:02d} - {b:02d}", "dezena_a": a, "dezena_b": b, "ocorrencias": cnt}
            for (a, b), cnt in pair_counter.most_common(25)
        ]
    )
    return cooc, top_pairs


def summary_report(df: pd.DataFrame) -> dict:
    """Resumo estatístico completo da base carregada."""
    num_stats = number_statistics(df)
    chi2 = chi_square_uniformity_test(num_stats["frequencia"].to_numpy())
    profiles = historical_profiles(df)

    return {
        "n_draws": len(df),
        "chi_square": chi2,
        "number_stats": num_stats,
        "profiles": profiles,
        "heatmap": volante_heatmap_matrix(df),
        "mean_sum": round(float(profiles["soma"].mean()), 2) if not profiles.empty else 0.0,
        "std_sum": round(float(profiles["soma"].std()), 2) if not profiles.empty else 0.0,
        "median_sum": round(float(profiles["soma"].median()), 2) if not profiles.empty else 0.0,
    }
