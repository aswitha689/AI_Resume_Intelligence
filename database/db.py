import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


DB_PATH = Path(__file__).resolve().parent / "history.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the analysis history table if it does not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                resume_name TEXT NOT NULL,
                job_title TEXT NOT NULL,
                match_score REAL NOT NULL,
                match_label TEXT NOT NULL,
                matched_req_count INTEGER NOT NULL,
                total_req_count INTEGER NOT NULL,
                profile_json TEXT NOT NULL,
                requirements_json TEXT NOT NULL,
                match_result_json TEXT NOT NULL,
                recommendations_json TEXT
            )
            """
        )
        conn.commit()


def save_analysis(
    resume_name: str,
    profile_dict: dict[str, Any],
    requirements_dict: dict[str, Any],
    match_result: dict[str, Any],
    recommendations_dict: Optional[dict[str, Any]] = None,
) -> int:
    """Save a completed resume-job analysis and return the new record ID."""
    init_db()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    job_title = requirements_dict.get("job_title") or "Untitled Role"
    matched_req = len(match_result.get("matched_required_skills", []))
    total_req = matched_req + len(match_result.get("missing_required_skills", []))

    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                created_at,
                resume_name,
                job_title,
                match_score,
                match_label,
                matched_req_count,
                total_req_count,
                profile_json,
                requirements_json,
                match_result_json,
                recommendations_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                resume_name or "Pasted Resume",
                job_title,
                float(match_result.get("match_score", 0.0)),
                match_result.get("match_label", "Match"),
                matched_req,
                total_req,
                json.dumps(profile_dict),
                json.dumps(requirements_dict),
                json.dumps(match_result),
                json.dumps(recommendations_dict) if recommendations_dict else None,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def update_analysis_recommendations(
    record_id: int,
    recommendations_dict: dict[str, Any],
) -> None:
    """Attach generated recommendations to an existing saved analysis."""
    init_db()
    with _connect() as conn:
        conn.execute(
            "UPDATE analyses SET recommendations_json = ? WHERE id = ?",
            (json.dumps(recommendations_dict), record_id),
        )
        conn.commit()


def list_analyses(limit: int = 30) -> list[dict[str, Any]]:
    """Return recent saved analyses (metadata summary only)."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                created_at,
                resume_name,
                job_title,
                match_score,
                match_label,
                matched_req_count,
                total_req_count
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_analysis(record_id: int) -> Optional[dict[str, Any]]:
    """Fetch a single full saved analysis record by ID."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?",
            (record_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "resume_name": row["resume_name"],
        "job_title": row["job_title"],
        "match_score": row["match_score"],
        "match_label": row["match_label"],
        "matched_req_count": row["matched_req_count"],
        "total_req_count": row["total_req_count"],
        "profile": json.loads(row["profile_json"]),
        "requirements": json.loads(row["requirements_json"]),
        "match_result": json.loads(row["match_result_json"]),
        "recommendations": (
            json.loads(row["recommendations_json"])
            if row["recommendations_json"]
            else None
        ),
    }


def delete_analysis(record_id: int) -> None:
    """Delete a saved analysis by ID."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
        conn.commit()
