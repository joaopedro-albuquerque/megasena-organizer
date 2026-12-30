"""Importação, download oficial e geração de base de demonstração da Mega-Sena."""

from __future__ import annotations

import io
import json
import re
import ssl
import unicodedata
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

CAIXA_XLSX_URL = (
    "https://servicebus2.caixa.gov.br/portaldeloterias/api/resultados/download"
    "?modalidade=Mega-Sena"
)
COMMUNITY_API_URL = "https://loteriascaixa-api.herokuapp.com/api/megasena"


def _normalize_col(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return text


def _parse_br_money(value) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("R$", "").strip()
    if not text:
        return 0.0
    # Trata formato 1.234.567,89 ou 1234567.89
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return 0.0


def _parse_int(value) -> int:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 0
    try:
        return int(float(str(value).replace(".", "").replace(",", ".").strip()))
    except ValueError:
        return 0


def parse_dataframe(df: pd.DataFrame, source: str = "arquivo") -> list[dict]:
    """Converte um DataFrame (Caixa XLSX ou CSV genérico) em lista padronizada de concursos."""
    if df.empty:
        return []

    # Caso a planilha da Caixa tenha linhas de cabeçalho deslocadas, encontra a linha com 'Concurso'
    cols_norm = [_normalize_col(c) for c in df.columns]
    if "concurso" not in cols_norm:
        for idx in range(min(15, len(df))):
            row_vals = [_normalize_col(v) for v in df.iloc[idx].tolist()]
            if "concurso" in row_vals:
                df = df.iloc[idx + 1 :].copy()
                df.columns = row_vals
                cols_norm = row_vals
                break
    else:
        df = df.copy()
        df.columns = cols_norm

    def find_col(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in df.columns:
                return cand
        for col in df.columns:
            for cand in candidates:
                if cand in col:
                    return col
        return None

    col_concurso = find_col(["concurso", "numero"])
    col_data = find_col(["data_do_sorteio", "data_sorteio", "data"])

    ball_cols = []
    for i in range(1, 7):
        col = find_col([f"bola{i}", f"bola_{i}", f"d{i}", f"dezena{i}", f"dezena_{i}", f"{i}a_dezena"])
        if col:
            ball_cols.append(col)

    if not col_concurso or len(ball_cols) != 6:
        raise ValueError(
            "Não foi possível identificar as colunas de Concurso e as 6 dezenas (Bola1..Bola6 ou d1..d6). "
            f"Colunas encontradas: {list(df.columns)}"
        )

    col_g6 = find_col(["ganhadores_6_acertos", "ganhadores_sena"])
    col_p6 = find_col(["rateio_6_acertos", "premio_sena"])
    col_g5 = find_col(["ganhadores_5_acertos", "ganhadores_quina"])
    col_p5 = find_col(["rateio_5_acertos", "premio_quina"])
    col_g4 = find_col(["ganhadores_4_acertos", "ganhadores_quadra"])
    col_p4 = find_col(["rateio_4_acertos", "premio_quadra"])

    records: list[dict] = []
    for _, row in df.iterrows():
        concurso = _parse_int(row[col_concurso])
        if concurso <= 0:
            continue
        nums = [_parse_int(row[c]) for c in ball_cols]
        if len(set(nums)) != 6 or min(nums) < 1 or max(nums) > 60:
            continue
        nums.sort()

        raw_date = row[col_data] if col_data else ""
        if hasattr(raw_date, "strftime"):
            data_str = raw_date.strftime("%d/%m/%Y")
        else:
            data_str = str(raw_date or "").strip()

        records.append(
            {
                "concurso": concurso,
                "data": data_str,
                "d1": nums[0],
                "d2": nums[1],
                "d3": nums[2],
                "d4": nums[3],
                "d5": nums[4],
                "d6": nums[5],
                "ganhadores_sena": _parse_int(row[col_g6]) if col_g6 else 0,
                "premio_sena": _parse_br_money(row[col_p6]) if col_p6 else 0.0,
                "ganhadores_quina": _parse_int(row[col_g5]) if col_g5 else 0,
                "premio_quina": _parse_br_money(row[col_p5]) if col_p5 else 0.0,
                "ganhadores_quadra": _parse_int(row[col_g4]) if col_g4 else 0,
                "premio_quadra": _parse_br_money(row[col_p4]) if col_p4 else 0.0,
                "source": source,
            }
        )

    return records


def load_from_file(file_obj: str | Path | BinaryIO, filename: str = "") -> list[dict]:
    """Lê concursos a partir de um arquivo local ou upload (.xlsx ou .csv)."""
    name = filename.lower() if filename else str(file_obj).lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        df = pd.read_excel(file_obj, engine="openpyxl")
    else:
        # Tenta detectar separador automaticamente (',' ou ';')
        if isinstance(file_obj, (str, Path)):
            content = Path(file_obj).read_bytes()
        else:
            content = file_obj.read()
        sample = content[:4096].decode("utf-8", errors="ignore")
        sep = ";" if sample.count(";") > sample.count(",") else ","
        df = pd.read_csv(io.BytesIO(content), sep=sep)
    return parse_dataframe(df, source="arquivo_local")


def fetch_official_draws(timeout: int = 25) -> tuple[list[dict], str]:
    """Tenta baixar o histórico oficial da Caixa (XLSX) ou API comunitária pública."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
        )
    }
    errors: list[str] = []

    # Tentativa 1: Planilha oficial da Caixa
    try:
        req = urllib.request.Request(CAIXA_XLSX_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
        records = parse_dataframe(df, source="caixa_oficial")
        if records:
            return records, "caixa_oficial"
    except Exception as exc:
        errors.append(f"Caixa XLSX: {exc}")

    # Tentativa 2: API comunitária pública (JSON)
    try:
        req = urllib.request.Request(COMMUNITY_API_URL, headers=headers)
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        records = []
        for item in payload:
            dezenas = sorted(int(d) for d in item.get("dezenas", []))
            if len(dezenas) != 6:
                continue
            premiacoes = {p.get("faixa"): p for p in item.get("premiacoes", [])}
            records.append(
                {
                    "concurso": int(item["concurso"]),
                    "data": str(item.get("data", "")),
                    "d1": dezenas[0],
                    "d2": dezenas[1],
                    "d3": dezenas[2],
                    "d4": dezenas[3],
                    "d5": dezenas[4],
                    "d6": dezenas[5],
                    "ganhadores_sena": int(premiacoes.get(1, {}).get("ganhadores", 0) or 0),
                    "premio_sena": float(premiacoes.get(1, {}).get("valorPremio", 0.0) or 0.0),
                    "ganhadores_quina": int(premiacoes.get(2, {}).get("ganhadores", 0) or 0),
                    "premio_quina": float(premiacoes.get(2, {}).get("valorPremio", 0.0) or 0.0),
                    "ganhadores_quadra": int(premiacoes.get(3, {}).get("ganhadores", 0) or 0),
                    "premio_quadra": float(premiacoes.get(3, {}).get("valorPremio", 0.0) or 0.0),
                    "source": "api_publica",
                }
            )
        if records:
            return records, "api_publica"
    except Exception as exc:
        errors.append(f"API Pública: {exc}")

    raise RuntimeError(
        "Não foi possível baixar o histórico online automaticamente. "
        "Você pode importar a planilha oficial (.xlsx/.csv) da Caixa manualmente ou usar a base simulada.\n"
        + " | ".join(errors)
    )


def generate_demo_dataset(n_draws: int = 2800, seed: int = 42) -> list[dict]:
    """Gera uma base sintética uniforme (1..60) para testes offline do painel."""
    rng = np.random.default_rng(seed)
    start_date = date(1996, 3, 11)
    records: list[dict] = []

    for idx in range(1, n_draws + 1):
        nums = sorted(int(x) for x in rng.choice(np.arange(1, 61), size=6, replace=False))
        draw_date = start_date + timedelta(days=int(idx * 3.5))
        sena_winners = int(rng.poisson(0.25))
        quina_winners = int(rng.integers(25, 180))
        quadra_winners = int(rng.integers(1800, 9500))
        records.append(
            {
                "concurso": idx,
                "data": draw_date.strftime("%d/%m/%Y"),
                "d1": nums[0],
                "d2": nums[1],
                "d3": nums[2],
                "d4": nums[3],
                "d5": nums[4],
                "d6": nums[5],
                "ganhadores_sena": sena_winners,
                "premio_sena": round(float(rng.uniform(3_000_000, 65_000_000)), 2) if sena_winners > 0 else 0.0,
                "ganhadores_quina": quina_winners,
                "premio_quina": round(float(rng.uniform(22_000, 78_000)), 2),
                "ganhadores_quadra": quadra_winners,
                "premio_quadra": round(float(rng.uniform(650, 1_450)), 2),
                "source": "demo_simulado",
            }
        )
    return records
