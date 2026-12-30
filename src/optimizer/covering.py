"""Algoritmos de cobertura combinatória (fechamentos/desdobramentos) e diversidade de carteira."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.constants import DRAW_SIZE, MAX_NUMBER, MIN_NUMBER
from src.optimizer.scoring import (
    ProfileFilterConfig,
    anti_popularity_score,
    passes_profile_filter,
    profile_typicality_score,
)


@dataclass
class CoveringResult:
    """Resultado de um fechamento matemático C(v, 6, t, m)."""

    pool: list[int]
    games: list[list[int]]
    target_hits: int  # t: garantia (ex: 4 = Quadra, 5 = Quina)
    if_hits_in_pool: int  # m: condição (ex: se acertar 4, 5 ou 6 dentro do pool)
    total_scenarios: int
    covered_scenarios: int
    coverage_pct: float
    exact_guarantee: bool
    note: str = ""


def _combos_to_binary_matrix(combos: list[tuple[int, ...]], pool_size: int) -> np.ndarray:
    mat = np.zeros((len(combos), pool_size), dtype=np.int16)
    for row_idx, comb in enumerate(combos):
        mat[row_idx, list(comb)] = 1
    return mat


def generate_covering_design(
    pool: Sequence[int],
    guarantee_hits: int = 4,
    if_hits: int = 5,
    max_games: int | None = None,
    prefer_anti_popularity: bool = True,
    seed: int = 42,
) -> CoveringResult:
    """
    Gera um fechamento matemático C(v, 6, t=guarantee_hits, m=if_hits) sobre o `pool` escolhido.

    Exemplo:
      - pool com 12 dezenas, guarantee_hits=4, if_hits=5:
        gera um conjunto compacto de jogos de 6 dezenas que garante >= 4 acertos (Quadra)
        sempre que 5 das dezenas sorteadas estiverem entre as 12 do pool.
    """
    clean_pool = sorted(set(int(x) for x in pool))
    v = len(clean_pool)
    if v < DRAW_SIZE:
        raise ValueError(f"O pool precisa de pelo menos {DRAW_SIZE} dezenas (recebido: {v}).")
    if clean_pool[0] < MIN_NUMBER or clean_pool[-1] > MAX_NUMBER:
        raise ValueError("Todas as dezenas do pool devem estar entre 1 e 60.")
    if not (3 <= guarantee_hits <= 5):
        raise ValueError("A garantia (t) deve ser 3 (Terno), 4 (Quadra) ou 5 (Quina).")
    if not (guarantee_hits <= if_hits <= 6):
        raise ValueError("A condição (m) deve estar entre a garantia (t) e 6.")

    if v == DRAW_SIZE:
        return CoveringResult(
            pool=clean_pool,
            games=[clean_pool],
            target_hits=guarantee_hits,
            if_hits_in_pool=if_hits,
            total_scenarios=1,
            covered_scenarios=1,
            coverage_pct=100.0,
            exact_guarantee=True,
            note="Pool com exatamente 6 dezenas (1 jogo simples).",
        )

    rng = np.random.default_rng(seed)

    # 1. Universo de cenários alvo (subconjuntos de tamanho `if_hits`)
    total_target_combos = math.comb(v, if_hits)
    exact_targets = total_target_combos <= 15_000
    if exact_targets:
        target_idx_combos = list(itertools.combinations(range(v), if_hits))
    else:
        # Amostra grande representativa quando C(v, m) é muito grande (ex: v >= 18, m = 6)
        seen_t: set[tuple[int, ...]] = set()
        target_idx_combos = []
        sample_size = 12_000
        while len(target_idx_combos) < sample_size:
            c = tuple(sorted(int(x) for x in rng.choice(v, size=if_hits, replace=False)))
            if c not in seen_t:
                seen_t.add(c)
                target_idx_combos.append(c)

    # 2. Universo de jogos candidatos de 6 dezenas dentro do pool
    total_cand_combos = math.comb(v, DRAW_SIZE)
    if total_cand_combos <= 6_000:
        cand_idx_combos = list(itertools.combinations(range(v), DRAW_SIZE))
    else:
        seen_c: set[tuple[int, ...]] = set()
        cand_idx_combos = []
        while len(cand_idx_combos) < 6_000:
            c = tuple(sorted(int(x) for x in rng.choice(v, size=DRAW_SIZE, replace=False)))
            if c not in seen_c:
                seen_c.add(c)
                cand_idx_combos.append(c)

    target_mat = _combos_to_binary_matrix(target_idx_combos, v)
    cand_mat = _combos_to_binary_matrix(cand_idx_combos, v)

    # Matriz booleana (n_cands, n_targets): True se candidato cobre cenário com >= guarantee_hits
    cover_mat = (cand_mat @ target_mat.T) >= guarantee_hits

    # Pequeno bônus de desempate baseado na qualidade do bilhete (não prejudica o ganho combinatório)
    tie_breaker = np.zeros(len(cand_idx_combos), dtype=np.float64)
    if prefer_anti_popularity:
        for i, comb in enumerate(cand_idx_combos):
            real_game = [clean_pool[idx] for idx in comb]
            tie_breaker[i] = (
                0.002 * anti_popularity_score(real_game)
                + 0.001 * profile_typicality_score(real_game)
            )

    n_targets = len(target_idx_combos)
    uncovered = np.ones(n_targets, dtype=bool)
    selected_indices: list[int] = []
    used_mask = np.zeros(len(cand_idx_combos), dtype=bool)
    limit = max_games if (max_games is not None and max_games > 0) else len(cand_idx_combos)

    # Greedy Set Cover vetorizado
    while uncovered.any() and len(selected_indices) < limit:
        gains = cover_mat[:, uncovered].sum(axis=1).astype(np.float64)
        gains[used_mask] = -1.0
        best_gain = gains.max()
        if best_gain <= 0:
            break
        scores = gains + tie_breaker
        scores[used_mask] = -1.0
        best_idx = int(np.argmax(scores))

        selected_indices.append(best_idx)
        used_mask[best_idx] = True
        uncovered[cover_mat[best_idx]] = False

    # Redundancy pruning: remove qualquer jogo cuja remoção mantenha 100% dos cenários já cobertos
    if len(selected_indices) > 1:
        covered_by_selected = cover_mat[selected_indices]
        coverage_counts = covered_by_selected.sum(axis=0)
        kept: list[int] = []
        for pos, idx in enumerate(selected_indices):
            row = cover_mat[idx]
            # Se todos os cenários que este jogo cobre também são cobertos por outros (>= 2), remove!
            if not np.any((coverage_counts == 1) & row):
                coverage_counts = coverage_counts - row.astype(coverage_counts.dtype)
            else:
                kept.append(idx)
        selected_indices = kept

    final_covered = int((~uncovered).sum())
    coverage_pct = round(final_covered / n_targets * 100.0, 2) if n_targets > 0 else 100.0
    exact_guarantee = exact_targets and (final_covered == n_targets)

    games = [sorted(clean_pool[idx] for idx in cand_idx_combos[sel]) for sel in selected_indices]
    games.sort()

    note = (
        f"Garantia matemática exata: 100% dos {n_targets:,} cenários de {if_hits} acertos no pool cobertos."
        if exact_guarantee
        else (
            f"Cobertura de {coverage_pct:.2f}% ({final_covered:,}/{n_targets:,} cenários "
            + ("exatos" if exact_targets else "amostrados")
            + ")."
        )
    )

    return CoveringResult(
        pool=clean_pool,
        games=games,
        target_hits=guarantee_hits,
        if_hits_in_pool=if_hits,
        total_scenarios=n_targets,
        covered_scenarios=final_covered,
        coverage_pct=coverage_pct,
        exact_guarantee=exact_guarantee,
        note=note,
    )


def optimize_diverse_portfolio(
    n_games: int,
    pool: Sequence[int] | None = None,
    fixed_numbers: Sequence[int] | None = None,
    excluded_numbers: Sequence[int] | None = None,
    profile_filter: ProfileFilterConfig | None = None,
    weight_antipop: float = 0.5,
    weight_profile: float = 0.3,
    weight_diversity: float = 1.0,
    max_overlap: int = 2,
    seed: int = 42,
    candidate_multiplier: int = 45,
) -> list[list[int]]:
    """
    Gera `n_games` jogos de 6 dezenas maximizando cobertura e diversidade entre cartões,
    respeitando dezenas fixas/excluídas e filtros estatísticos opcionais.
    """
    if n_games <= 0:
        return []

    fixed = sorted(set(int(x) for x in (fixed_numbers or [])))
    excluded = set(int(x) for x in (excluded_numbers or []))

    if len(fixed) >= DRAW_SIZE:
        raise ValueError("Você pode escolher no máximo 5 dezenas fixas por jogo de 6 dezenas.")
    if any(n in excluded for n in fixed):
        raise ValueError("Uma dezena não pode ser fixa e excluída ao mesmo tempo.")

    base_pool = list(range(MIN_NUMBER, MAX_NUMBER + 1)) if pool is None else sorted(set(int(x) for x in pool))
    available = [n for n in base_pool if n not in excluded and n not in fixed]
    needed = DRAW_SIZE - len(fixed)

    if len(available) < needed:
        raise ValueError(
            f"Dezenas disponíveis insuficientes ({len(available)}) para completar {needed} posições."
        )

    cfg = profile_filter or ProfileFilterConfig(enabled=False)
    rng = np.random.default_rng(seed)

    # 1. Gera banco rico de candidatos válidos
    target_candidates = min(max(n_games * candidate_multiplier, 600), 6000)
    max_attempts = target_candidates * 20
    candidates: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    available_arr = np.array(available, dtype=int)

    for _ in range(max_attempts):
        if len(candidates) >= target_candidates:
            break
        picked = rng.choice(available_arr, size=needed, replace=False)
        game = tuple(sorted(fixed + [int(x) for x in picked]))
        if game in seen:
            continue
        if passes_profile_filter(game, cfg):
            seen.add(game)
            candidates.append(game)

    # Fallback se o filtro estiver muito restritivo
    if len(candidates) < n_games:
        for _ in range(n_games * 100):
            if len(candidates) >= max(n_games * 5, 100):
                break
            picked = rng.choice(available_arr, size=needed, replace=False)
            game = tuple(sorted(fixed + [int(x) for x in picked]))
            if game not in seen:
                seen.add(game)
                candidates.append(game)

    if not candidates:
        raise RuntimeError("Não foi possível gerar combinações candidatas com as restrições informadas.")

    # Pré-calcula scores intrínsecos de cada candidato
    base_scores = np.array(
        [
            weight_antipop * anti_popularity_score(c) + weight_profile * profile_typicality_score(c)
            for c in candidates
        ],
        dtype=np.float64,
    )

    cand_sets = [set(c) for c in candidates]
    cand_pairs = [set(itertools.combinations(c, 2)) for c in candidates]
    cand_triples = [set(itertools.combinations(c, 3)) for c in candidates]

    # 2. Seleção gulosa maximizando cobertura de dezenas, pares, ternos + score intrínseco
    selected_idx: list[int] = []
    used_mask = np.zeros(len(candidates), dtype=bool)
    num_usage = np.zeros(MAX_NUMBER + 1, dtype=int)
    covered_pairs: set[tuple[int, int]] = set()
    covered_triples: set[tuple[int, int, int]] = set()

    effective_max_overlap = max(max_overlap, len(fixed))

    # Primeiro jogo: melhor score intrínseco
    first_idx = int(np.argmax(base_scores))
    selected_idx.append(first_idx)
    used_mask[first_idx] = True
    for n in candidates[first_idx]:
        num_usage[n] += 1
    covered_pairs.update(cand_pairs[first_idx])
    covered_triples.update(cand_triples[first_idx])

    while len(selected_idx) < min(n_games, len(candidates)):
        best_idx = -1
        best_val = -1e18

        for i in range(len(candidates)):
            if used_mask[i]:
                continue
            cset = cand_sets[i]
            # Máxima interseção com jogos já escolhidos
            max_ov = max(len(cset & cand_sets[s]) for s in selected_idx)

            # Penalidade pesada se estourar o limite de sobreposição desejado
            overlap_penalty = 0.0
            if max_ov > effective_max_overlap:
                overlap_penalty = 45.0 * (max_ov - effective_max_overlap)

            # Recompensa por cobrir dezenas menos usadas, novos pares e novos ternos
            new_nums_bonus = sum(1.0 / (1.0 + num_usage[n]) for n in candidates[i])
            new_pairs = len(cand_pairs[i] - covered_pairs) / 15.0
            new_triples = len(cand_triples[i] - covered_triples) / 20.0

            diversity_score = (
                12.0 * new_nums_bonus
                + 28.0 * new_pairs
                + 35.0 * new_triples
                - 12.0 * max_ov
                - overlap_penalty
            )

            total_val = base_scores[i] + weight_diversity * diversity_score
            if total_val > best_val:
                best_val = total_val
                best_idx = i

        if best_idx < 0:
            break
        selected_idx.append(best_idx)
        used_mask[best_idx] = True
        for n in candidates[best_idx]:
            num_usage[n] += 1
        covered_pairs.update(cand_pairs[best_idx])
        covered_triples.update(cand_triples[best_idx])

    result = [list(candidates[i]) for i in selected_idx]
    result.sort()
    return result


def evaluate_portfolio_coverage(games: Sequence[Sequence[int]]) -> dict:
    """Calcula métricas objetivas de cobertura, eficiência e diversidade de um conjunto de jogos."""
    if not games:
        return {
            "n_games": 0,
            "unique_numbers": 0,
            "number_coverage_pct": 0.0,
            "unique_pairs": 0,
            "pair_efficiency_pct": 0.0,
            "unique_triples": 0,
            "triple_efficiency_pct": 0.0,
            "unique_quads": 0,
            "quad_efficiency_pct": 0.0,
            "avg_overlap": 0.0,
            "max_overlap": 0,
            "avg_antipop_score": 0.0,
            "avg_profile_score": 0.0,
            "number_balance": {},
        }

    clean = [sorted(int(x) for x in g) for g in games]
    n_games = len(clean)
    all_nums: dict[int, int] = {}
    pairs: set[tuple[int, int]] = set()
    triples: set[tuple[int, int, int]] = set()
    quads: set[tuple[int, int, int, int]] = set()

    for g in clean:
        for x in g:
            all_nums[x] = all_nums.get(x, 0) + 1
        pairs.update(itertools.combinations(g, 2))
        triples.update(itertools.combinations(g, 3))
        quads.update(itertools.combinations(g, 4))

    overlaps = []
    sets = [set(g) for g in clean]
    for i in range(n_games):
        for j in range(i + 1, n_games):
            overlaps.append(len(sets[i] & sets[j]))

    max_possible_pairs = min(math.comb(MAX_NUMBER, 2), n_games * math.comb(DRAW_SIZE, 2))
    max_possible_triples = min(math.comb(MAX_NUMBER, 3), n_games * math.comb(DRAW_SIZE, 3))
    max_possible_quads = min(math.comb(MAX_NUMBER, 4), n_games * math.comb(DRAW_SIZE, 4))

    antipop_scores = [anti_popularity_score(g) for g in clean]
    profile_scores = [profile_typicality_score(g) for g in clean]

    return {
        "n_games": n_games,
        "unique_numbers": len(all_nums),
        "number_coverage_pct": round(len(all_nums) / MAX_NUMBER * 100.0, 1),
        "unique_pairs": len(pairs),
        "pair_efficiency_pct": round(len(pairs) / max_possible_pairs * 100.0, 1) if max_possible_pairs else 0.0,
        "unique_triples": len(triples),
        "triple_efficiency_pct": round(len(triples) / max_possible_triples * 100.0, 1) if max_possible_triples else 0.0,
        "unique_quads": len(quads),
        "quad_efficiency_pct": round(len(quads) / max_possible_quads * 100.0, 1) if max_possible_quads else 0.0,
        "avg_overlap": round(float(np.mean(overlaps)), 2) if overlaps else 0.0,
        "max_overlap": int(max(overlaps)) if overlaps else 0,
        "avg_antipop_score": round(float(np.mean(antipop_scores)), 1),
        "avg_profile_score": round(float(np.mean(profile_scores)), 1),
        "number_balance": dict(sorted(all_nums.items())),
    }
