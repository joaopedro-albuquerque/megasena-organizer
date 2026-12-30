"""Constantes matemáticas, estruturais e de regras da Mega-Sena."""

from __future__ import annotations

import math

MIN_NUMBER = 1
MAX_NUMBER = 60
DRAW_SIZE = 6
TOTAL_COMBINATIONS = math.comb(MAX_NUMBER, DRAW_SIZE)  # 50.063.860

# Valor padrão editável pelo usuário no painel (Caixa Econômica Federal)
DEFAULT_SINGLE_BET_PRICE = 5.00

# Conjunto de dezenas especiais entre 1 e 60
PRIMES = frozenset({
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59,
})

FIBONACCI = frozenset({1, 2, 3, 5, 8, 13, 21, 34, 55})

# Moldura do volante 6x10 (bordas superior, inferior, esquerda e direita)
FRAME_NUMBERS = frozenset(
    n for n in range(MIN_NUMBER, MAX_NUMBER + 1)
    if (n - 1) // 10 in (0, 5) or (n - 1) % 10 in (0, 9)
)

# Estatísticas teóricas exatas de uma combinação uniforme de 6 dezenas em {1..60}
THEORETICAL_MEAN_SUM = DRAW_SIZE * (MIN_NUMBER + MAX_NUMBER) / 2.0  # 183.0
# Variância da soma sem reposição: k * (N^2 - 1)/12 * (N - k)/(N - 1)
THEORETICAL_VAR_SUM = (
    DRAW_SIZE * (MAX_NUMBER**2 - 1) / 12.0 * (MAX_NUMBER - DRAW_SIZE) / (MAX_NUMBER - 1)
)
THEORETICAL_STD_SUM = math.sqrt(THEORETICAL_VAR_SUM)  # ~40.18


def volante_position(number: int) -> tuple[int, int, int]:
    """Retorna (linha 0..5, coluna 0..9, quadrante 1..4) da dezena no volante 6x10."""
    if not (MIN_NUMBER <= number <= MAX_NUMBER):
        raise ValueError(f"Dezena inválida: {number}. Deve estar entre {MIN_NUMBER} e {MAX_NUMBER}.")
    row = (number - 1) // 10
    col = (number - 1) % 10
    if row < 3 and col < 5:
        quadrant = 1
    elif row < 3 and col >= 5:
        quadrant = 2
    elif row >= 3 and col < 5:
        quadrant = 3
    else:
        quadrant = 4
    return row, col, quadrant


def multiple_bet_combinations(k: int) -> int:
    """Quantidade de apostas simples equivalentes em uma aposta múltipla de k dezenas."""
    if not (DRAW_SIZE <= k <= 20):
        raise ValueError("Uma aposta da Mega-Sena deve ter entre 6 e 20 dezenas.")
    return math.comb(k, DRAW_SIZE)


def multiple_bet_cost(k: int, single_bet_price: float = DEFAULT_SINGLE_BET_PRICE) -> float:
    """Custo de uma aposta de k dezenas dado o preço unitário da aposta simples."""
    return multiple_bet_combinations(k) * single_bet_price


def win_probabilities(k: int = DRAW_SIZE) -> dict[str, float]:
    """Probabilidades matemáticas exatas (1 em X) de Sena, Quina e Quadra para aposta de k dezenas."""
    if not (DRAW_SIZE <= k <= 20):
        raise ValueError("k deve estar entre 6 e 20.")
    p_sena = math.comb(k, 6) / TOTAL_COMBINATIONS
    p_quina = (math.comb(k, 5) * math.comb(MAX_NUMBER - k, 1)) / TOTAL_COMBINATIONS
    p_quadra = (math.comb(k, 4) * math.comb(MAX_NUMBER - k, 2)) / TOTAL_COMBINATIONS
    return {
        "sena_prob": p_sena,
        "quina_prob": p_quina,
        "quadra_prob": p_quadra,
        "sena_1_in": (1.0 / p_sena) if p_sena > 0 else float("inf"),
        "quina_1_in": (1.0 / p_quina) if p_quina > 0 else float("inf"),
        "quadra_1_in": (1.0 / p_quadra) if p_quadra > 0 else float("inf"),
    }
