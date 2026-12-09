"""SQLite persistence for extraction records (parameterised SQL only)."""
import json, sqlite3
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS extractions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_name TEXT NOT NULL, fields_json TEXT NOT NULL,
  status TEXT NOT NULL, needs_review INTEGER NOT NULL,
  created_at TEXT NOT NULL DEFAULT (datetime('now')))"""

class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI serves requests on worker threads
        # while the Store is created on the startup thread.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def save(self, image_name, record):
        cur = self._conn.execute(
            "INSERT INTO extractions (image_name, fields_json, status, needs_review) "
            "VALUES (?, ?, ?, ?)",
            (image_name, json.dumps(record["fields"], ensure_ascii=False),
             record["status"], int(record["needs_review"])))
        self._conn.commit()
        return cur.lastrowid

    def count(self):
        return self._conn.execute("SELECT COUNT(*) FROM extractions").fetchone()[0]
