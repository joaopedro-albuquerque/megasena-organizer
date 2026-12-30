"""Pontuação de perfil estatístico e score anti-popularidade (redução de divisão de prêmio)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.analytics.stats import draw_profile_metrics
from src.constants import THEORETICAL_MEAN_SUM, THEORETICAL_STD_SUM, volante_position


@dataclass(frozen=True)
class ProfileFilterConfig:
    """Filtros opcionais baseados na região típica da distribuição das combinações."""

    enabled: bool = True
    sum_min: int = 125
    sum_max: int = 240
    allowed_evens: tuple[int, ...] = (2, 3, 4)
    max_consecutive_pairs: int = 1
    min_quadrants: int = 3
    min_rows: int = 3
    max_dates_1_31: int = 4  # Reduz concentração excessiva em datas (1-31)


def passes_profile_filter(numbers: Sequence[int], cfg: ProfileFilterConfig) -> bool:
    """Verifica se uma combinação atende aos filtros de perfil escolhidos."""
    if not cfg.enabled:
        return True
    m = draw_profile_metrics(list(numbers))
    if not (cfg.sum_min <= m["soma"] <= cfg.sum_max):
        return False
    if m["pares"] not in cfg.allowed_evens:
        return False
    if m["consecutivos"] > cfg.max_consecutive_pairs:
        return False
    if m["quadrantes_ocupados"] < cfg.min_quadrants:
        return False
    if m["linhas_ocupadas"] < cfg.min_rows:
        return False
    if m["datas_1_31"] > cfg.max_dates_1_31:
        return False
    return True


def anti_popularity_score(numbers: Sequence[int]) -> float:
    """
    Score de 0 a 100 estimando o quão pouco 'óbvia' (menos propensa a dividir prêmio) é a aposta.

    Penaliza padrões comprovadamente super-apostados por humanos:
    - Concentração excessiva de datas (1..31)
    - Múltiplos de 5 e de 10
    - Sequências aritméticas / números consecutivos
    - Padrões visuais no volante (tudo na mesma linha, mesma coluna ou diagonal)
    - Combinações famosas (ex.: 1..6, 4-8-15-16-23-42)
    """
    nums = sorted(int(x) for x in numbers)
    score = 100.0

    # 1. Excesso de datas (1..31): média esperada é ~3.1; 5 ou 6 datas são muito populares
    dates_count = sum(1 for n in nums if n <= 31)
    if dates_count == 6:
        score -= 28.0
    elif dates_count == 5:
        score -= 16.0
    elif dates_count == 4:
        score -= 5.0
    elif dates_count <= 2:
        score += 4.0  # Leve bônus por favorecer 32..60 (menos apostados)

    # 2. Números consecutivos (sequências como 12-13-14)
    diffs = [b - a for a, b in zip(nums, nums[1:])]
    consec = sum(1 for d in diffs if d == 1)
    score -= consec * 9.0
    # Trinca consecutiva (ex: 7-8-9)
    if any(diffs[i] == 1 and diffs[i + 1] == 1 for i in range(len(diffs) - 1)):
        score -= 14.0

    # 3. Progressão aritmética constante ou quase constante (ex: 5-10-15-20-25-30 ou 2-4-6-8-10-12)
    if len(set(diffs)) == 1:
        score -= 35.0
    elif len(set(diffs)) == 2:
        score -= 12.0

    # 4. Excesso de múltiplos de 5 ou terminações iguais
    mult5 = sum(1 for n in nums if n % 5 == 0)
    if mult5 >= 4:
        score -= 20.0
    elif mult5 == 3:
        score -= 8.0

    endings = [n % 10 for n in nums]
    max_same_ending = max(endings.count(e) for e in set(endings))
    if max_same_ending >= 4:
        score -= 18.0
    elif max_same_ending == 3:
        score -= 7.0

    # 5. Padrões geométricos no volante 6x10
    positions = [volante_position(n) for n in nums]
    rows = [p[0] for p in positions]
    cols = [p[1] for p in positions]
    quads = {p[2] for p in positions}

    if len(set(rows)) <= 2:
        score -= 18.0
    if len(set(cols)) <= 2:
        score -= 18.0
    if len(quads) <= 2:
        score -= 10.0

    # Diagonal perfeita no volante
    diag1 = {r - c for r, c, _ in positions}
    diag2 = {r + c for r, c, _ in positions}
    if len(diag1) == 1 or len(diag2) == 1:
        score -= 25.0

    # 6. Sequências culturalmente famosas (ex: Lost)
    famous_sets = [
        {4, 8, 15, 16, 23, 42},
        {1, 2, 3, 4, 5, 6},
        {7, 14, 21, 28, 35, 42},
        {10, 20, 30, 40, 50, 60},
    ]
    num_set = set(nums)
    for fset in famous_sets:
        overlap = len(num_set & fset)
        if overlap >= 5:
            score -= 25.0

    return round(max(0.0, min(100.0, score)), 1)


def profile_typicality_score(numbers: Sequence[int]) -> float:
    """
    Score de 0 a 100 medindo o quão próximo o jogo está da região de massa
    da distribuição combinatória teórica (soma, paridade, espalhamento no volante).
    """
    m = draw_profile_metrics(list(numbers))
    score = 100.0

    # Distância da soma em desvios-padrão (z-score)
    z_sum = abs(m["soma"] - THEORETICAL_MEAN_SUM) / THEORETICAL_STD_SUM
    score -= min(35.0, z_sum * 15.0)

    # Equilíbrio par/ímpar (3/3 ideal, 2/4 ou 4/2 muito comuns)
    even_dist = abs(m["pares"] - 3)
    score -= {0: 0.0, 1: 6.0, 2: 18.0, 3: 32.0}[even_dist]

    # Espalhamento por quadrantes e linhas
    if m["quadrantes_ocupados"] == 4:
        score += 4.0
    elif m["quadrantes_ocupados"] == 3:
        score += 0.0
    else:
        score -= 15.0

    if m["linhas_ocupadas"] < 3:
        score -= 14.0

    # Consecutivos
    if m["consecutivos"] >= 2:
        score -= (m["consecutivos"] - 1) * 10.0

    return round(max(0.0, min(100.0, score)), 1)
