"""User accounts and per-user prediction history, stored in a local SQLite database.

Passwords are never stored in plain text: each one is hashed with PBKDF2-HMAC-SHA256
and a random 16-byte salt (Python standard library only, no extra dependencies).
"""
import hashlib
import hmac
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from src.config import DATA_DIR

DB_PATH = DATA_DIR / "app.db"
PBKDF2_ROUNDS = 200_000
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_]{3,20}$")
MIN_PASSWORD = 6

DEMO_USER = ("demo", "demo123", "Demo User")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT UNIQUE NOT NULL COLLATE NOCASE,
    full_name  TEXT NOT NULL,
    salt       TEXT NOT NULL,
    pw_hash    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    review     TEXT NOT NULL,
    label      TEXT NOT NULL,
    confidence REAL NOT NULL,
    model      TEXT NOT NULL,
    source     TEXT NOT NULL DEFAULT 'single'
);
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id, created_at);
"""


class AuthError(ValueError):
    """Raised with a user-friendly message when sign-up or sign-in fails."""


# ------------------------------------------------------------------ connection
@contextmanager
def connect(db_path: Path | None = None):
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db(db_path: Path | None = None, seed_demo: bool = True):
    with connect(db_path) as con:
        con.executescript(SCHEMA)
    if seed_demo:
        try:
            create_user(*DEMO_USER, db_path=db_path)
        except AuthError:
            pass  # already exists


# ------------------------------------------------------------------ passwords
def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, PBKDF2_ROUNDS).hex()


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------ users
def create_user(username: str, password: str, full_name: str, db_path: Path | None = None) -> dict:
    username, full_name = username.strip(), full_name.strip()
    if not full_name:
        raise AuthError("Please enter your name.")
    if not USERNAME_RE.match(username):
        raise AuthError("Username must be 3–20 characters: letters, numbers or underscores.")
    if len(password) < MIN_PASSWORD:
        raise AuthError(f"Password must be at least {MIN_PASSWORD} characters.")
    salt = os.urandom(16)
    try:
        with connect(db_path) as con:
            cur = con.execute(
                "INSERT INTO users (username, full_name, salt, pw_hash, created_at) VALUES (?,?,?,?,?)",
                (username, full_name, salt.hex(), _hash(password, salt), _now()))
            uid = cur.lastrowid
    except sqlite3.IntegrityError:
        raise AuthError("That username is already taken.") from None
    return get_user(uid, db_path)


def authenticate(username: str, password: str, db_path: Path | None = None) -> dict:
    with connect(db_path) as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if row is None or not hmac.compare_digest(_hash(password, bytes.fromhex(row["salt"])), row["pw_hash"]):
        raise AuthError("Incorrect username or password.")
    return _public(row)


def get_user(user_id: int, db_path: Path | None = None) -> dict | None:
    with connect(db_path) as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _public(row) if row else None


def change_password(user_id: int, old: str, new: str, db_path: Path | None = None):
    with connect(db_path) as con:
        row = con.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None or not hmac.compare_digest(_hash(old, bytes.fromhex(row["salt"])), row["pw_hash"]):
            raise AuthError("Your current password is incorrect.")
        if len(new) < MIN_PASSWORD:
            raise AuthError(f"New password must be at least {MIN_PASSWORD} characters.")
        salt = os.urandom(16)
        con.execute("UPDATE users SET salt = ?, pw_hash = ? WHERE id = ?",
                    (salt.hex(), _hash(new, salt), user_id))


def update_name(user_id: int, full_name: str, db_path: Path | None = None):
    if not full_name.strip():
        raise AuthError("Name cannot be empty.")
    with connect(db_path) as con:
        con.execute("UPDATE users SET full_name = ? WHERE id = ?", (full_name.strip(), user_id))


def _public(row: sqlite3.Row) -> dict:
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"],
            "created_at": row["created_at"]}


# ------------------------------------------------------------------ history
def add_prediction(user_id: int, review: str, label: str, confidence: float, model: str,
                   source: str = "single", db_path: Path | None = None, created_at: str | None = None):
    with connect(db_path) as con:
        con.execute("INSERT INTO predictions (user_id, created_at, review, label, confidence, model, source)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (user_id, created_at or _now(), review, label, float(confidence), model, source))


def get_history(user_id: int, limit: int | None = None, db_path: Path | None = None) -> list[dict]:
    sql = "SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC, id DESC"
    args: tuple = (user_id,)
    if limit:
        sql += " LIMIT ?"
        args += (limit,)
    with connect(db_path) as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def clear_history(user_id: int, db_path: Path | None = None) -> int:
    with connect(db_path) as con:
        return con.execute("DELETE FROM predictions WHERE user_id = ?", (user_id,)).rowcount
