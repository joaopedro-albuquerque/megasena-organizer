"""Persistência local em SQLite para concursos históricos e conjuntos de jogos."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "megasena.db"


class MegaSenaStorage:
    """Gerencia o banco SQLite local da aplicação."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS draws (
                    concurso INTEGER PRIMARY KEY,
                    data TEXT NOT NULL,
                    d1 INTEGER NOT NULL,
                    d2 INTEGER NOT NULL,
                    d3 INTEGER NOT NULL,
                    d4 INTEGER NOT NULL,
                    d5 INTEGER NOT NULL,
                    d6 INTEGER NOT NULL,
                    ganhadores_sena INTEGER DEFAULT 0,
                    premio_sena REAL DEFAULT 0.0,
                    ganhadores_quina INTEGER DEFAULT 0,
                    premio_quina REAL DEFAULT 0.0,
                    ganhadores_quadra INTEGER DEFAULT 0,
                    premio_quadra REAL DEFAULT 0.0,
                    source TEXT DEFAULT 'manual'
                );

                CREATE TABLE IF NOT EXISTS game_sets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nome TEXT NOT NULL,
                    estrategia TEXT NOT NULL,
                    criado_em TEXT NOT NULL,
                    custo_estimado REAL DEFAULT 0.0,
                    notas TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS games (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    set_id INTEGER NOT NULL,
                    dezenas TEXT NOT NULL,
                    score_antipop REAL DEFAULT 0.0,
                    score_perfil REAL DEFAULT 0.0,
                    FOREIGN KEY (set_id) REFERENCES game_sets(id) ON DELETE CASCADE
                );
                """
            )

    def upsert_draws(self, rows: Iterable[dict]) -> int:
        """Insere ou atualiza concursos históricos. Retorna a quantidade gravada."""
        records = []
        for r in rows:
            nums = sorted(int(r[f"d{i}"]) for i in range(1, 7))
            if len(set(nums)) != 6 or nums[0] < 1 or nums[-1] > 60:
                continue
            records.append(
                (
                    int(r["concurso"]),
                    str(r.get("data", "")),
                    nums[0], nums[1], nums[2], nums[3], nums[4], nums[5],
                    int(r.get("ganhadores_sena", 0) or 0),
                    float(r.get("premio_sena", 0.0) or 0.0),
                    int(r.get("ganhadores_quina", 0) or 0),
                    float(r.get("premio_quina", 0.0) or 0.0),
                    int(r.get("ganhadores_quadra", 0) or 0),
                    float(r.get("premio_quadra", 0.0) or 0.0),
                    str(r.get("source", "import")),
                )
            )

        if not records:
            return 0

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO draws (
                    concurso, data, d1, d2, d3, d4, d5, d6,
                    ganhadores_sena, premio_sena,
                    ganhadores_quina, premio_quina,
                    ganhadores_quadra, premio_quadra,
                    source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(concurso) DO UPDATE SET
                    data = excluded.data,
                    d1 = excluded.d1, d2 = excluded.d2, d3 = excluded.d3,
                    d4 = excluded.d4, d5 = excluded.d5, d6 = excluded.d6,
                    ganhadores_sena = excluded.ganhadores_sena,
                    premio_sena = excluded.premio_sena,
                    ganhadores_quina = excluded.ganhadores_quina,
                    premio_quina = excluded.premio_quina,
                    ganhadores_quadra = excluded.ganhadores_quadra,
                    premio_quadra = excluded.premio_quadra,
                    source = excluded.source
                """,
                records,
            )
        return len(records)

    def clear_draws(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM draws;")

    def get_draws_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM draws ORDER BY concurso ASC",
                conn,
            )
        return df

    def get_draw_summary(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    MIN(concurso) AS primeiro,
                    MAX(concurso) AS ultimo,
                    GROUP_CONCAT(DISTINCT source) AS sources
                FROM draws
                """
            ).fetchone()
            latest = conn.execute(
                "SELECT * FROM draws ORDER BY concurso DESC LIMIT 1"
            ).fetchone()

        return {
            "total": int(row["total"]) if row and row["total"] else 0,
            "primeiro": row["primeiro"] if row else None,
            "ultimo": row["ultimo"] if row else None,
            "sources": row["sources"] if row and row["sources"] else "",
            "latest": dict(latest) if latest else None,
        }

    def save_game_set(
        self,
        nome: str,
        estrategia: str,
        games: Sequence[Sequence[int]],
        custo_estimado: float = 0.0,
        notas: str = "",
        scores_antipop: Sequence[float] | None = None,
        scores_perfil: Sequence[float] | None = None,
    ) -> int:
        criado_em = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO game_sets (nome, estrategia, criado_em, custo_estimado, notas)
                VALUES (?, ?, ?, ?, ?)
                """,
                (nome, estrategia, criado_em, float(custo_estimado), notas),
            )
            set_id = int(cur.lastrowid)

            rows = []
            for idx, game in enumerate(games):
                sorted_nums = sorted(int(x) for x in game)
                s_anti = float(scores_antipop[idx]) if scores_antipop is not None else 0.0
                s_perf = float(scores_perfil[idx]) if scores_perfil is not None else 0.0
                rows.append((set_id, json.dumps(sorted_nums), s_anti, s_perf))

            conn.executemany(
                """
                INSERT INTO games (set_id, dezenas, score_antipop, score_perfil)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
        return set_id

    def list_game_sets(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT gs.*, COUNT(g.id) AS qtd_jogos
                FROM game_sets gs
                LEFT JOIN games g ON g.set_id = gs.id
                GROUP BY gs.id
                ORDER BY gs.id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_games_by_set(self, set_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM games WHERE set_id = ? ORDER BY id ASC",
                (set_id,),
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            item["dezenas"] = json.loads(item["dezenas"])
            result.append(item)
        return result

    def delete_game_set(self, set_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM game_sets WHERE id = ?", (set_id,))
