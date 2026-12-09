"""SQLite persistence for inspection records."""
import json, sqlite3
from pathlib import Path

SCHEMA = """CREATE TABLE IF NOT EXISTS inspections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  point_id TEXT NOT NULL, record_json TEXT NOT NULL,
  status TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (datetime('now')))"""

class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI serves requests on worker threads
        # while the Store is created on the startup thread.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def save(self, record):
        cur = self._conn.execute(
            "INSERT INTO inspections (point_id, record_json, status) VALUES (?, ?, ?)",
            (record["point_id"], json.dumps(record, ensure_ascii=False), record["status"]))
        self._conn.commit()
        return cur.lastrowid

    def count(self):
        return self._conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
