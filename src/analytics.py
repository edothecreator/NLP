"""SQLite usage analytics containing event metadata and prediction labels."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from src.config import DATA_DIR

DATABASE = (Path(os.environ["DARIJA_ANALYTICS_DB"]) if os.environ.get("DARIJA_ANALYTICS_DB")
            else DATA_DIR / "analytics" / "usage.sqlite3")
DEMO_CAPTURE = DATA_DIR / "analytics" / "demo_capture.sqlite3"
EVENTS = {
    "page_view", "analysis_submit", "agent_start", "agent_step", "agent_success", "agent_error",
    "agent_rating", "assistant_query", "report_download", "prediction_correction",
}
FEATURES = {"analysis", "agent", "assistant", "dashboard", "models"}


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


class Analytics:
    def __init__(self, path=DATABASE):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                    id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    batch_id TEXT NOT NULL REFERENCES batches(id),
                    comment_id TEXT NOT NULL,
                    original TEXT NOT NULL,
                    corrected TEXT,
                    PRIMARY KEY (batch_id, comment_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    name TEXT NOT NULL,
                    feature TEXT NOT NULL,
                    batch_id TEXT REFERENCES batches(id),
                    step TEXT,
                    status TEXT,
                    value REAL
                );
                CREATE INDEX IF NOT EXISTS events_mode_date ON events(mode, created_at);
                CREATE INDEX IF NOT EXISTS batches_mode_date ON batches(mode, created_at);
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def event(self, name, feature, *, mode="live", batch_id=None, step=None, status=None, value=None):
        with self.connection() as db:
            self._event(db, name, feature, mode, batch_id, step, status, value)

    @staticmethod
    def _event(db, name, feature, mode, batch_id=None, step=None, status=None, value=None):
        if name not in EVENTS or feature not in FEATURES or mode not in {"live", "demo"}:
            raise ValueError("Unknown analytics event")
        db.execute(
            "INSERT INTO events(created_at, mode, name, feature, batch_id, step, status, value) VALUES (?,?,?,?,?,?,?,?)",
            (now(), mode, name, feature, batch_id, step, status, value),
        )

    def create_batch(self, predictions, *, mode="live"):
        batch_id = uuid4().hex
        with self.connection() as db:
            db.execute("INSERT INTO batches VALUES (?,?,?)", (batch_id, mode, now()))
            db.executemany(
                "INSERT INTO predictions(batch_id, comment_id, original) VALUES (?,?,?)",
                [(batch_id, key, entry["label"]) for key, entry in predictions.items()],
            )
            self._event(db, "analysis_submit", "analysis", mode, batch_id, value=len(predictions))
        return batch_id

    def correct(self, batch_id, comment_id, label):
        if label not in {"negative", "neutral", "positive", "mixed"}:
            raise ValueError("Unknown sentiment label")
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT original, corrected, mode FROM predictions JOIN batches ON batch_id = id
                WHERE batch_id = ? AND comment_id = ?
            """, (batch_id, comment_id)).fetchone()
            if row is None:
                raise ValueError("Unknown prediction")
            updated = None if label == row["original"] else label
            if updated == row["corrected"]:
                return False
            db.execute(
                "UPDATE predictions SET corrected = ? WHERE batch_id = ? AND comment_id = ?",
                (updated, batch_id, comment_id),
            )
            self._event(db, "prediction_correction", "analysis", row["mode"], batch_id)
        return True

    def dashboard(self, mode="live", days=30):
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        with self.connection() as db:
            db.execute("BEGIN")
            counts = db.execute("""
                SELECT COUNT(DISTINCT batches.id) AS batches, COUNT(predictions.comment_id) AS predictions,
                       COUNT(predictions.corrected) AS corrected
                FROM batches LEFT JOIN predictions ON batches.id = predictions.batch_id
                WHERE mode = ? AND created_at >= ?
            """, (mode, cutoff)).fetchone()
            distribution = db.execute("""
                SELECT COALESCE(corrected, original) AS sentiment, COUNT(*) AS count
                FROM predictions JOIN batches ON batches.id = batch_id
                WHERE mode = ? AND created_at >= ? GROUP BY sentiment
            """, (mode, cutoff)).fetchall()
            usage = db.execute("""
                SELECT feature, name, COUNT(*) AS count
                FROM events WHERE mode = ? AND created_at >= ? GROUP BY feature, name
                ORDER BY count DESC, feature
            """, (mode, cutoff)).fetchall()
            ratings = db.execute("""
                SELECT COUNT(value) AS ratings, AVG(value) AS average_rating
                FROM events WHERE mode = ? AND created_at >= ? AND name = 'agent_rating'
            """, (mode, cutoff)).fetchone()
            recent = db.execute("""
                SELECT created_at, name, feature, step, status, value
                FROM events WHERE mode = ? AND created_at >= ? ORDER BY id DESC LIMIT 50
            """, (mode, cutoff)).fetchall()
        return {
            **dict(counts),
            "correction_rate": counts["corrected"] / counts["predictions"] if counts["predictions"] else 0,
            "ratings": int(ratings["ratings"]),
            "average_rating": None if ratings["average_rating"] is None else float(ratings["average_rating"]),
            "distribution": [dict(row) for row in distribution],
            "usage": [dict(row) for row in usage],
            "recent": [dict(row) for row in recent],
        }
