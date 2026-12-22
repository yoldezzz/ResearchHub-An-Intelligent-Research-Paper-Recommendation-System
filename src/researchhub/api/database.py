"""Two SQLite files: catalog.db (papers, rebuilt from the dataset) and app.db (accounts and their data)."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .. import config

DIR = config.ROOT / "data" / "app"

APP_SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE, display_name TEXT NOT NULL,
  password_hash TEXT NOT NULL, dataset_row INTEGER, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, expires_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS library(
  user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, paper_id INTEGER NOT NULL,
  is_read INTEGER NOT NULL DEFAULT 0, added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(user_id, paper_id));
CREATE TABLE IF NOT EXISTS marks(
  user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, paper_id INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('liked', 'watchlist')), added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY(user_id, paper_id, kind));
CREATE TABLE IF NOT EXISTS dismissed(
  user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE, paper_id INTEGER NOT NULL, PRIMARY KEY(user_id, paper_id));
CREATE TABLE IF NOT EXISTS interests(
  user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK(kind IN ('topic', 'hidden_topic', 'keyword')), value TEXT NOT NULL,
  PRIMARY KEY(user_id, kind, value));
"""

# Columns added after the first version; existing accounts are kept
NEW_COLUMNS = {"is_admin": "INTEGER NOT NULL DEFAULT 0", "onboarded": "INTEGER NOT NULL DEFAULT 0", "background": "TEXT NOT NULL DEFAULT ''"}

CATALOG_SCHEMA = """
CREATE TABLE papers(id INTEGER PRIMARY KEY, title TEXT NOT NULL, abstract TEXT NOT NULL, topic INTEGER NOT NULL,
  field INTEGER NOT NULL, saves INTEGER NOT NULL, links INTEGER NOT NULL, added_order INTEGER NOT NULL);
CREATE INDEX papers_topic ON papers(topic);
CREATE INDEX papers_field ON papers(field);
CREATE TABLE paper_tags(paper_id INTEGER NOT NULL, tag TEXT NOT NULL, PRIMARY KEY(tag, paper_id)) WITHOUT ROWID;
CREATE INDEX tags_paper ON paper_tags(paper_id);
CREATE TABLE citations(paper_id INTEGER NOT NULL, other_id INTEGER NOT NULL, PRIMARY KEY(paper_id, other_id)) WITHOUT ROWID;
CREATE VIRTUAL TABLE paper_text USING fts5(title, abstract, tags, content='', tokenize='porter unicode61');
"""


class Database:
    def __init__(self, folder: Path = DIR, catalog: Path | None = None):
        self.app_path, self.catalog_path = Path(folder) / "app.db", Path(catalog or Path(folder) / "catalog.db")
        Path(folder).mkdir(parents=True, exist_ok=True)
        with self.app() as c:
            c.executescript(APP_SCHEMA)
            have = {r["name"] for r in c.execute("PRAGMA table_info(users)")}
            for name, kind in NEW_COLUMNS.items():
                if name not in have:
                    c.execute(f"ALTER TABLE users ADD COLUMN {name} {kind}")

    @contextmanager
    def app(self):
        c = sqlite3.connect(self.app_path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        try:
            with c:            # commit on success, roll back on error
                yield c
        finally:
            c.close()

    @contextmanager
    def catalog(self):
        c = sqlite3.connect(f"file:{self.catalog_path.as_posix()}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        try:
            yield c
        finally:
            c.close()
