from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping, Sequence

from worldcup_jepa.db.models import SCHEMA_STATEMENTS


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @contextmanager
    def session(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.session() as connection:
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)

    def execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        with self.session() as connection:
            connection.execute(sql, tuple(params))

    def executemany(self, sql: str, params: Iterable[Iterable[Any]]) -> None:
        with self.session() as connection:
            connection.executemany(sql, [tuple(row) for row in params])

    def upsert_rows(
        self,
        table: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        conflict_columns: Sequence[str],
        update_columns: Sequence[str] | None = None,
    ) -> int:
        with self.session() as connection:
            return upsert_rows(
                connection,
                table,
                rows,
                conflict_columns=conflict_columns,
                update_columns=update_columns,
            )

    def fetch_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self.session() as connection:
            return connection.execute(sql, tuple(params)).fetchone()

    def fetch_all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self.session() as connection:
            return connection.execute(sql, tuple(params)).fetchall()


def upsert_rows(
    connection: sqlite3.Connection,
    table: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    conflict_columns: Sequence[str],
    update_columns: Sequence[str] | None = None,
) -> int:
    if not rows:
        return 0

    columns = list(rows[0].keys())
    if update_columns is None:
        locked_columns = set(conflict_columns) | {"created_at"}
        update_columns = [column for column in columns if column not in locked_columns]

    placeholders = ", ".join("?" for _ in columns)
    column_sql = ", ".join(columns)
    conflict_sql = ", ".join(conflict_columns)
    if update_columns:
        assignment_sql = ", ".join(
            f"{column} = excluded.{column}" for column in update_columns
        )
        sql = (
            f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) "
            f"ON CONFLICT ({conflict_sql}) DO UPDATE SET {assignment_sql}"
        )
    else:
        sql = (
            f"INSERT INTO {table} ({column_sql}) VALUES ({placeholders}) "
            f"ON CONFLICT ({conflict_sql}) DO NOTHING"
        )

    params = [tuple(row[column] for column in columns) for row in rows]
    connection.executemany(sql, params)
    return len(rows)
