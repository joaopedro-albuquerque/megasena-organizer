"""Conferência automática de jogos e exportação formatada."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def check_games_against_draw(
    games: Sequence[Sequence[int]],
    drawn_numbers: Sequence[int],
) -> pd.DataFrame:
    """Confere uma lista de jogos contra um sorteio específico de 6 dezenas."""
    draw_set = set(int(x) for x in drawn_numbers)
    if len(draw_set) != 6:
        raise ValueError("O sorteio para conferência deve conter exatamente 6 dezenas distintas.")

    rows = []
    for idx, game in enumerate(games, start=1):
        nums = sorted(int(x) for x in game)
        matched = sorted(draw_set.intersection(nums))
        hits = len(matched)
        faixa = {6: "SENA", 5: "QUINA", 4: "QUADRA", 3: "Terno"}.get(hits, "-")
        rows.append(
            {
                "jogo": idx,
                "dezenas": " - ".join(f"{n:02d}" for n in nums),
                "acertos": hits,
                "faixa": faixa,
                "dezenas_acertadas": " - ".join(f"{n:02d}" for n in matched) if matched else "-",
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["acertos", "jogo"], ascending=[False, True]).reset_index(drop=True)
    return df


def export_games_txt(games: Sequence[Sequence[int]], title: str = "Jogos Mega-Sena") -> str:
    """Formata jogos em texto limpo pronto para conferência ou impressão."""
    lines = [title, "=" * len(title), ""]
    for idx, g in enumerate(games, start=1):
        formatted = "  ".join(f"{int(n):02d}" for n in sorted(g))
        lines.append(f"Jogo {idx:03d}:  {formatted}")
    return "\n".join(lines) + "\n"


def export_games_csv(games: Sequence[Sequence[int]]) -> str:
    """Exporta jogos em CSV padronizado (jogo, d1..d6)."""
    records = []
    for idx, g in enumerate(games, start=1):
        nums = sorted(int(x) for x in g)
        rec = {"jogo": idx}
        for i, val in enumerate(nums, start=1):
            rec[f"d{i}"] = f"{val:02d}"
        records.append(rec)
    return pd.DataFrame(records).to_csv(index=False)
