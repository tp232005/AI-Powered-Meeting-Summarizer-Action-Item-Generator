"""
SQLite-based Knowledge Base for meeting storage and search.
Uses FTS5 for full-text search across meetings.
Thread-safe: each thread gets its own connection via threading.local().
"""
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
import config


class KnowledgeBase:
    """Persistent meeting storage with full-text search."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DB_PATH
        self._local = threading.local()   # Fix #1 & #3: thread-local storage
        self._actor = threading.local()
        self._init_db()

    def set_actor(self, user_id: int = None, organization_id: int = None):
        """Scope subsequent reads and writes to the authenticated actor."""
        self._actor.user_id = user_id
        self._actor.organization_id = organization_id

    def _scope(self, alias: str = "") -> tuple[str, tuple]:
        user_id = getattr(self._actor, "user_id", None)
        organization_id = getattr(self._actor, "organization_id", None)
        prefix = f"{alias}." if alias else ""
        if user_id is None:
            return f" WHERE {prefix}user_id IS NULL AND {prefix}organization_id IS NULL", ()
        return f" WHERE {prefix}user_id = ? AND {prefix}organization_id = ?", (user_id, organization_id)

    def _get_conn(self) -> sqlite3.Connection:
        """Return a per-thread SQLite connection (Fix #1)."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            if self.db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return self._local.conn

    def close(self):
        """Close this thread's database connection (Fix #2)."""
        conn = getattr(self._local, "conn", None)
        if conn:
            conn.close()
            self._local.conn = None

    def _init_db(self):
        """Create tables if they don't exist."""
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                date TEXT NOT NULL,
                transcript TEXT NOT NULL,
                analysis TEXT NOT NULL,
                user_id INTEGER REFERENCES users(id),
                organization_id INTEGER REFERENCES organizations(id),
                visibility TEXT NOT NULL DEFAULT 'private',
                short_summary TEXT,
                detailed_summary TEXT,
                decisions_count INTEGER DEFAULT 0,
                tasks_count INTEGER DEFAULT 0,
                speakers_count INTEGER DEFAULT 0,
                sentiment TEXT,
                productivity_score INTEGER DEFAULT 0,
                word_count INTEGER DEFAULT 0,
                recording_path TEXT,
                recording_name TEXT,
                recording_type TEXT,
                recording_size INTEGER,
                recording_duration REAL,
                created_at TEXT DEFAULT (datetime('now'))
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS meetings_fts USING fts5(
                title, transcript, short_summary, detailed_summary,
                content='meetings',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS meetings_ai AFTER INSERT ON meetings BEGIN
                INSERT INTO meetings_fts(rowid, title, transcript, short_summary, detailed_summary)
                VALUES (new.id, new.title, new.transcript, new.short_summary, new.detailed_summary);
            END;

            CREATE TRIGGER IF NOT EXISTS meetings_ad AFTER DELETE ON meetings BEGIN
                INSERT INTO meetings_fts(meetings_fts, rowid, title, transcript, short_summary, detailed_summary)
                VALUES('delete', old.id, old.title, old.transcript, old.short_summary, old.detailed_summary);
            END;

            CREATE TRIGGER IF NOT EXISTS meetings_au AFTER UPDATE ON meetings BEGIN
                INSERT INTO meetings_fts(meetings_fts, rowid, title, transcript, short_summary, detailed_summary)
                VALUES('delete', old.id, old.title, old.transcript, old.short_summary, old.detailed_summary);
                INSERT INTO meetings_fts(rowid, title, transcript, short_summary, detailed_summary)
                VALUES (new.id, new.title, new.transcript, new.short_summary, new.detailed_summary);
            END;
        """)
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(meetings)")}
        for name, definition in (
            ("user_id", "INTEGER REFERENCES users(id)"),
            ("organization_id", "INTEGER REFERENCES organizations(id)"),
            ("visibility", "TEXT NOT NULL DEFAULT 'private'"),
            ("recording_path", "TEXT"),
            ("recording_name", "TEXT"),
            ("recording_type", "TEXT"),
            ("recording_size", "INTEGER"),
            ("recording_duration", "REAL"),
        ):
            if name not in columns:
                conn.execute(f"ALTER TABLE meetings ADD COLUMN {name} {definition}")
        conn.commit()

    # ── CRUD Operations ──

    def save(
        self,
        title: str,
        transcript: str,
        analysis: dict,
        recording_path: str = None,
        recording_name: str = None,
        recording_type: str = None,
        recording_duration: float = None,
    ) -> int:
        """Save meeting text and analysis, with an optional managed recording file."""
        conn = self._get_conn()
        stored_recording = None
        try:
            if recording_path:
                source = Path(recording_path)
                if not source.is_file():
                    raise FileNotFoundError(f"Meeting recording not found: {source}")
                extension = source.suffix.lower()
                if extension not in config.SUPPORTED_AUDIO_EXTENSIONS:
                    raise ValueError(f"Unsupported recording format: {extension or 'unknown'}")
                recording_size = source.stat().st_size
                if recording_size <= 0 or recording_size > config.MAX_AUDIO_FILE_SIZE_BYTES:
                    raise ValueError("Meeting recording is empty or exceeds the configured upload limit.")
                media_type = recording_type or ("video" if extension in {
                    ".mp4", ".mov", ".mkv", ".avi", ".flv", ".wmv"
                } else "audio")
                if media_type not in {"audio", "video"}:
                    raise ValueError("Recording type must be audio or video.")
                actor_id = getattr(self._actor, "user_id", None)
                actor_directory = f"user_{actor_id}" if actor_id is not None else "unassigned"
                relative_path = Path(actor_directory) / f"{uuid.uuid4().hex}{extension}"
                recordings_root = Path(config.RECORDINGS_DIR).resolve()
                destination = (recordings_root / relative_path).resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.is_relative_to(recordings_root):
                    raise ValueError("Invalid meeting recording destination.")
                temporary_destination = destination.with_suffix(destination.suffix + ".tmp")
                try:
                    shutil.copyfile(source, temporary_destination)
                    os.replace(temporary_destination, destination)
                finally:
                    if temporary_destination.exists():
                        temporary_destination.unlink()
                stored_recording = {
                    "path": relative_path.as_posix(),
                    "name": Path(recording_name or source.name).name,
                    "type": media_type,
                    "size": recording_size,
                    "duration": recording_duration,
                    "destination": destination,
                }

            if analysis.get("demo_key"):
                scope, params = self._scope()
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute("SELECT id FROM meetings" + scope +
                    " AND json_extract(analysis,'$.demo_key')=?", (*params,analysis["demo_key"])).fetchone()
                if existing:
                    conn.rollback()
                    return existing[0]
            cursor = conn.execute(
                """INSERT INTO meetings
                   (title, date, transcript, analysis, user_id, organization_id, visibility,
                    short_summary, detailed_summary,
                    decisions_count, tasks_count, speakers_count, sentiment,
                    productivity_score, word_count, recording_path, recording_name,
                    recording_type, recording_size, recording_duration)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    title,
                    analysis.get("timestamp", datetime.now().isoformat()),
                    transcript,
                    json.dumps(analysis, default=str),
                    getattr(self._actor, "user_id", None),
                    getattr(self._actor, "organization_id", None),
                    analysis.get("visibility", "private"),
                    analysis.get("short_summary", ""),
                    analysis.get("detailed_summary", ""),
                    len(analysis.get("decisions", [])),
                    len(analysis.get("tasks", [])),
                    analysis.get("stats", {}).get("speaker_count", 0),
                    analysis.get("sentiment", {}).get("label", "neutral"),
                    analysis.get("productivity_score", {}).get("total", 0),
                    analysis.get("stats", {}).get("word_count", 0),
                    stored_recording["path"] if stored_recording else None,
                    stored_recording["name"] if stored_recording else None,
                    stored_recording["type"] if stored_recording else None,
                    stored_recording["size"] if stored_recording else None,
                    stored_recording["duration"] if stored_recording else None,
                ),
            )
            conn.commit()
            return cursor.lastrowid
        except Exception:
            conn.rollback()
            if stored_recording and stored_recording["destination"].exists():
                stored_recording["destination"].unlink()
            raise

    def get(self, meeting_id: int) -> Optional[dict]:
        """Get a single meeting by ID."""
        conn = self._get_conn()
        scope, params = self._scope()
        scope = scope.replace(" WHERE", " AND", 1) if scope else ""
        row = conn.execute(f"SELECT * FROM meetings WHERE id = ?{scope}", (meeting_id, *params)).fetchone()
        if row:
            result = dict(row)
            result["analysis"] = json.loads(result["analysis"])
            result["analysis"].setdefault("timestamp",result["date"])
            return result
        return None

    def list_meetings(self, limit: int = 50, offset: int = 0) -> list:
        """List all meetings, most recent first."""
        conn = self._get_conn()
        scope, params = self._scope()
        rows = conn.execute(
            """SELECT id, title, date, short_summary, decisions_count,
                      tasks_count, speakers_count, sentiment,
                      productivity_score, word_count, recording_path,
                      recording_name, recording_type, recording_size,
                      recording_duration, created_at
               FROM meetings""" + scope + " ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_recording_path(self, meeting_id: int) -> Optional[Path]:
        """Return a meeting's recording path after enforcing actor scope and path containment."""
        meeting = self.get(meeting_id)
        if not meeting or not meeting.get("recording_path"):
            return None
        recordings_root = Path(config.RECORDINGS_DIR).resolve()
        recording_path = (recordings_root / meeting["recording_path"]).resolve()
        if not recording_path.is_relative_to(recordings_root):
            raise ValueError("Stored meeting recording path is invalid.")
        return recording_path if recording_path.is_file() else None

    def delete(self, meeting_id: int) -> bool:
        """Delete a meeting by ID. Returns True only if a row was deleted (Fix #4)."""
        conn = self._get_conn()
        meeting = self.get(meeting_id)
        scope, params = self._scope()
        scope = scope.replace(" WHERE", " AND", 1) if scope else ""
        cursor = conn.execute(f"DELETE FROM meetings WHERE id = ?{scope}", (meeting_id, *params))
        conn.commit()
        if cursor.rowcount > 0 and meeting and meeting.get("recording_path"):
            recording_path = self.get_recording_path_for_record(meeting["recording_path"])
            if recording_path and recording_path.exists():
                recording_path.unlink()
        return cursor.rowcount > 0

    @staticmethod
    def get_recording_path_for_record(relative_path: str) -> Optional[Path]:
        """Resolve a database recording reference without allowing paths outside the media root."""
        recordings_root = Path(config.RECORDINGS_DIR).resolve()
        recording_path = (recordings_root / relative_path).resolve()
        if not recording_path.is_relative_to(recordings_root):
            raise ValueError("Stored meeting recording path is invalid.")
        return recording_path

    def edit_analysis(self, meeting_id, transform, title=None):
        """Read the newest scoped record and commit only the requested change."""
        scope, params = self._scope()
        if getattr(self._actor, "user_id", None) is None:
            raise PermissionError("Sign in to edit a meeting.")
        conn = self._get_conn()
        where = scope + " AND id = ?"
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT analysis FROM meetings" + where, (*params, meeting_id)).fetchone()
            if row is None:
                raise ValueError("The meeting is no longer available.")
            data = json.loads(row["analysis"])
            transform(data)
            conn.execute("UPDATE meetings SET analysis=?, short_summary=?, detailed_summary=?, tasks_count=?, decisions_count=?, title=COALESCE(?,title)" + where,
                         (json.dumps(data, ensure_ascii=False), data.get("short_summary",""),
                          data.get("detailed_summary",""), len(data.get("tasks",[])), len(data.get("decisions",[])), title, *params, meeting_id))

    def replace_reviewed_transcript(self, meeting_id, expected, transcript, analysis):
        """Atomic actor-scoped replacement, preserving meeting ID and media. FTS trigger refreshes."""
        if not transcript.strip() or getattr(self._actor, "user_id", None) is None:
            raise ValueError("Sign in and enter a transcript.")
        scope, params = self._scope()
        conn = self._get_conn()
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self.get(meeting_id)
            if not current or current["transcript"] != expected["transcript"] or current["analysis"] != expected["analysis"]:
                raise ValueError("Meeting changed. Reopen the review.")
            data = dict(analysis)
            data["original_transcript"] = current["analysis"].get("original_transcript", current["transcript"])
            data.setdefault("original_analysis_snapshot", current["analysis"].get("original_analysis_snapshot", current["analysis"]))
            data["reviewed_at"] = datetime.now().isoformat()
            conn.execute("UPDATE meetings SET transcript=?, analysis=?, short_summary=?, detailed_summary=?, decisions_count=?, tasks_count=?, speakers_count=?, sentiment=?, productivity_score=?, word_count=?" + scope + " AND id=?",
                (transcript, json.dumps(data,ensure_ascii=False),data.get("short_summary",""),data.get("detailed_summary",""),len(data.get("decisions",[])),len(data.get("tasks",[])),len(data.get("participants",[])),data.get("sentiment",{}).get("label","neutral"),data.get("productivity_score",{}).get("total",0),data.get("stats",{}).get("word_count",0),*params,meeting_id))

    def change_task(self, meeting_id, index, changes, expected):
        if not changes.get("task","").strip() or changes.get("status") not in ("pending","in progress","done"):
            raise ValueError("Enter a task and a valid status.")
        if changes.get("priority") not in ("low","medium","high","critical"):
            raise ValueError("Choose a valid priority.")
        def apply(data):
            rows = data.get("tasks", [])
            if not 0 <= index < len(rows) or rows[index] != expected:
                raise ValueError("This task changed. Refresh before editing.")
            rows[index].update(changes)
        self.edit_analysis(meeting_id,apply)

    def chart_rows(self, selected):
        """Read just the needed chart fields without loading transcript blobs."""
        scope, params = self._scope()
        chosen = {m["id"]: m for m in selected}
        sql = """SELECT id, json_extract(analysis,'$.participants'),
                 json_extract(analysis,'$.topics'),json_extract(analysis,'$.risks')
                 FROM meetings"""
        for mid, speakers, topics, risks in self._get_conn().execute(
                sql + scope + " ORDER BY date,id", params):
            if mid in chosen:
                yield chosen[mid], dict(participants=json.loads(speakers or "[]"),
                                        topics=json.loads(topics or "[]"),
                                        risks=json.loads(risks or "[]"))

    def workspace_rows(self):
        """Load one compact snapshot. Avoid reading every full transcript."""
        scope, params = self._scope()
        if getattr(self._actor, "user_id", None) is None:
            return []
        rows = self._get_conn().execute("""
            SELECT id,title,date,COALESCE(json_extract(analysis,'$.original_summaries.short_summary'),
                   short_summary) AS short_summary,recording_type,recording_duration,
                   decisions_count,tasks_count,productivity_score,speakers_count,
                   json_extract(analysis,'$.stats.estimated_duration') AS minutes,
                   COALESCE(NULLIF(json_extract(analysis,'$.analysis_mode'),''), recording_type, 'text') AS mode,
                   json_extract(analysis,'$.demo_key') AS demo,
                   COALESCE(json_extract(analysis,'$.review_status'),'Review pending') AS review,
                   json_extract(analysis,'$.decisions') AS choices,
                   json_extract(analysis,'$.participants') AS people,
                   json_extract(analysis,'$.activity') AS activity,
                   json_extract(analysis,'$.tasks') AS items
            FROM meetings""" + scope + " ORDER BY date DESC,id DESC",params)
        return [dict(r,items=json.loads(r["items"] or "[]")) for r in rows]

    def update_task_status(self, meeting_id: int, task_index: int, status: str) -> bool:
        """Persist a task status inside a saved meeting analysis."""
        if status not in {"pending", "in progress", "done"}:
            raise ValueError("Unsupported task status")
        meeting = self.get(meeting_id)
        if not meeting:
            return False
        tasks = meeting["analysis"].get("tasks", [])
        if task_index < 0 or task_index >= len(tasks):
            return False
        tasks[task_index]["status"] = status
        conn = self._get_conn()
        scope, params = self._scope()
        scope = scope.replace(" WHERE", " AND", 1) if scope else ""
        conn.execute(
            f"UPDATE meetings SET analysis = ? WHERE id = ?{scope}",
            (json.dumps(meeting["analysis"], default=str), meeting_id, *params),
        )
        conn.commit()
        return True

    # ── Search ──

    def search_records(self, meeting_id=None):
        """Read only the active scope, in a single query without recording bytes."""
        scope, params = self._scope()
        if meeting_id is not None:
            scope += (" AND " if scope else " WHERE ") + "id=?"
            params = (*params, meeting_id)
        sql = """SELECT id,title,date,transcript,analysis,short_summary,detailed_summary,
            decisions_count,tasks_count,speakers_count,sentiment,productivity_score,
            word_count,recording_name,recording_type,recording_path,recording_size,
            recording_duration FROM meetings"""
        for row in self._get_conn().execute(sql + scope + " ORDER BY date DESC,id DESC", params):
            yield dict(row, analysis=json.loads(row["analysis"] or "{}"))

    def search(self, query: str, limit: int = 20, meeting_id: int = None, field="All") -> list:
        """Literal Unicode substring search, with title matches ranked first."""
        from meeting_search import normalize, match_fields
        needle = normalize(query)
        if not needle:
            return []
        hits = []
        for record in self.search_records(meeting_id):
            data = record.pop("analysis")
            transcript = record.pop("transcript")
            source = data.get("original_summaries") or data
            fields = {"Title": record["title"], "Summary": [
                source.get("short_summary"), source.get("detailed_summary"),
                source.get("llm_summary"), source.get("bullet_points")],
                "Actions": [[t.get(k) for k in ("task","description","assignee","deadline","due_date","priority","status","notes")] for t in data.get("tasks",[])], "Decisions": data.get("decisions"),
                "Transcript": data.get("review_transcript") or transcript,
                "Participants": [data.get("participants"),data.get("participant_name_candidates")], "Risks": data.get("risks"),
                "Topics": [data.get("topics"), data.get("keywords")],
                "Follow-ups": [data.get("follow_ups"), data.get("followups"), data.get("tasks")],
                "Recording": [record.get("recording_name"), record.get("recording_type")]}
            matched = match_fields(needle, fields, field)
            if matched:
                hits.append(dict(record, matched_field=matched))
        hits.sort(key=lambda h: h["matched_field"] != "Title")
        return hits if limit < 0 else hits[:limit]

    # ── Analytics Aggregation ──

    def get_stats(self) -> dict:
        """Aggregate stats across all meetings (Fix #5: returns safe empty dict)."""
        conn = self._get_conn()
        scope, params = self._scope()
        row = conn.execute(
            """SELECT
                  COUNT(*) as total,
                  SUM(tasks_count) as total_tasks,
                  SUM(decisions_count) as total_decisions,
                  AVG(word_count) as avg_words,
                  AVG(productivity_score) as avg_productivity,
                  SUM(speakers_count) as total_speakers
             FROM meetings""" + scope,
             params,
         ).fetchone()

        if not row or row["total"] == 0:
            # Fix #5: return safe empty defaults instead of None
            return {
                "total": 0,
                "total_tasks": 0,
                "total_decisions": 0,
                "avg_words": 0,
                "avg_productivity": 0,
                "sentiments": {},
                "productivity_trend": [],
            }

        sentiment_rows = conn.execute(
            "SELECT sentiment, COUNT(*) as cnt FROM meetings" + scope + " GROUP BY sentiment",
            params,
        ).fetchall()
        sentiments = {r["sentiment"]: r["cnt"] for r in sentiment_rows}

        trend_rows = conn.execute(
            """SELECT title, productivity_score, date, tasks_count, decisions_count
             FROM meetings""" + scope + " ORDER BY created_at DESC LIMIT 10",
             params,
         ).fetchall()

        return {
            "total": row["total"],
            "total_tasks": row["total_tasks"] or 0,
            "total_decisions": row["total_decisions"] or 0,
            "avg_words": round(row["avg_words"] or 0),
            "avg_productivity": round(row["avg_productivity"] or 0),
            "sentiments": sentiments,
            "productivity_trend": [dict(r) for r in trend_rows],
        }

    def get_all_analyses(self) -> list:
        """Get all meeting analyses for cross-meeting analytics (Fix #7: LIMIT added)."""
        conn = self._get_conn()
        scope, params = self._scope()
        rows = conn.execute(
            "SELECT id, title, date, analysis, productivity_score FROM meetings" + scope + " ORDER BY created_at DESC LIMIT 100",
            params,
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["analysis"] = json.loads(d["analysis"])
            results.append(d)
        return results
