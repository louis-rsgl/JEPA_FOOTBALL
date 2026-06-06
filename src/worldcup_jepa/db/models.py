from __future__ import annotations

from dataclasses import dataclass


DEFAULT_SOURCE_NAME = "api-football"
COMPLETED_MATCH_STATUSES = {
    "completed",
    "finished",
    "after_extra_time",
    "after_penalties",
}


@dataclass(slots=True)
class MatchRecord:
    source_id: str
    competition_id: str | None
    season: str | None
    kickoff_at: str
    observed_at: str
    status: str
    home_team_id: str
    away_team_id: str
    home_score: int | None = None
    away_score: int | None = None


@dataclass(slots=True)
class AppearanceRecord:
    source_id: str
    match_id: str
    player_id: str
    team_id: str
    observed_at: str
    started: bool | None = None
    minutes: int | None = None
    position: str | None = None


SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS raw_payloads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        resource TEXT NOT NULL,
        query_key TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        payload_path TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL UNIQUE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS teams (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        name TEXT NOT NULL,
        country TEXT,
        is_national_team INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS players (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        name TEXT NOT NULL,
        first_name TEXT,
        last_name TEXT,
        nationality TEXT,
        birth_date TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS competitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        name TEXT NOT NULL,
        country TEXT,
        season TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS matches (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        competition_id TEXT,
        season TEXT,
        kickoff_at TEXT NOT NULL,
        observed_at TEXT NOT NULL,
        status TEXT NOT NULL,
        stage TEXT,
        venue_id TEXT,
        home_team_id TEXT NOT NULL,
        away_team_id TEXT NOT NULL,
        home_score INTEGER,
        away_score INTEGER,
        is_neutral INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS appearances (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        match_id TEXT NOT NULL,
        player_id TEXT NOT NULL,
        team_id TEXT NOT NULL,
        started INTEGER,
        minutes INTEGER,
        position TEXT,
        shirt_number INTEGER,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS availability_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        player_id TEXT NOT NULL,
        team_id TEXT,
        status TEXT NOT NULL,
        start_at TEXT,
        end_at TEXT,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS team_match_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        match_id TEXT NOT NULL,
        team_id TEXT NOT NULL,
        stat_type TEXT NOT NULL,
        stat_value TEXT,
        stat_numeric_value REAL,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS standings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        competition_id TEXT NOT NULL,
        season TEXT,
        team_id TEXT NOT NULL,
        group_name TEXT,
        rank INTEGER,
        points INTEGER,
        goals_diff INTEGER,
        form TEXT,
        standing_status TEXT,
        description TEXT,
        played INTEGER,
        wins INTEGER,
        draws INTEGER,
        losses INTEGER,
        goals_for INTEGER,
        goals_against INTEGER,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS squad_memberships (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        team_id TEXT NOT NULL,
        player_id TEXT NOT NULL,
        shirt_number INTEGER,
        position TEXT,
        age INTEGER,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS player_match_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id TEXT NOT NULL UNIQUE,
        source_name TEXT NOT NULL,
        match_id TEXT NOT NULL,
        team_id TEXT NOT NULL,
        player_id TEXT NOT NULL,
        minutes INTEGER,
        shirt_number INTEGER,
        position TEXT,
        rating REAL,
        captain INTEGER,
        substitute INTEGER,
        offsides INTEGER,
        shots_total INTEGER,
        shots_on INTEGER,
        goals_total INTEGER,
        goals_conceded INTEGER,
        assists INTEGER,
        saves INTEGER,
        passes_total INTEGER,
        passes_key INTEGER,
        passes_accuracy INTEGER,
        tackles_total INTEGER,
        tackles_blocks INTEGER,
        tackles_interceptions INTEGER,
        duels_total INTEGER,
        duels_won INTEGER,
        dribbles_attempts INTEGER,
        dribbles_success INTEGER,
        fouls_drawn INTEGER,
        fouls_committed INTEGER,
        cards_yellow INTEGER,
        cards_red INTEGER,
        penalty_won INTEGER,
        penalty_committed INTEGER,
        penalty_scored INTEGER,
        penalty_missed INTEGER,
        penalty_saved INTEGER,
        observed_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        data_version INTEGER NOT NULL,
        metadata_json TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS training_samples (
        sample_id TEXT PRIMARY KEY,
        match_id TEXT NOT NULL,
        cutoff_at TEXT NOT NULL,
        world_state_json TEXT NOT NULL,
        game_context_json TEXT NOT NULL,
        outcome_state_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
]
