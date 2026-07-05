"""Tests for session-history expiry (DB row TTL purge).

Also pins the mixed-timestamp-format compatibility: after the switch to
timezone-aware ISO strings (`+00:00`), a legacy row written with the old naive
format (no offset) must still be compared and expired correctly.
"""

from datetime import datetime, timedelta, timezone

import db.database as database


def _insert_session(conn, sid, updated_at):
    conn.execute(
        "INSERT INTO sessions (id, name, file_name, dataset_info, stage, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?)",
        (sid, "", "", "", "idle", updated_at, updated_at),
    )


def test_expire_old_sessions_cascades(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    database.init_db()

    old = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    new = datetime.now(timezone.utc).isoformat()
    with database._db_connection() as conn:
        _insert_session(conn, "old", old)
        _insert_session(conn, "new", new)
        conn.execute(
            "INSERT INTO messages (session_id, role, parts_json, timestamp) VALUES (?,?,?,?)",
            ("old", "user", "[]", old),
        )
        conn.commit()

    assert database.expire_old_sessions(ttl_days=30) == 1

    with database._db_connection() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM sessions").fetchall()]
        assert ids == ["new"]
        # ON DELETE CASCADE removed the old session's message too
        remaining = conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
        assert remaining == 0


def test_expire_deletes_legacy_naive_timestamp(tmp_path, monkeypatch):
    """A pre-migration row (naive isoformat, no '+00:00') still expires against
    the new timezone-aware cutoff."""
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "legacy.db"))
    database.init_db()

    # Old-format string exactly as datetime.utcnow().isoformat() used to produce
    # (naive — no tz offset), built without the deprecated call.
    legacy_old = (datetime.now(timezone.utc) - timedelta(days=40)).replace(tzinfo=None).isoformat()
    assert "+00:00" not in legacy_old  # confirm it's the naive/legacy shape
    aware_new = datetime.now(timezone.utc).isoformat()
    with database._db_connection() as conn:
        _insert_session(conn, "legacy", legacy_old)
        _insert_session(conn, "fresh", aware_new)
        conn.commit()

    assert database.expire_old_sessions(ttl_days=30) == 1
    with database._db_connection() as conn:
        ids = [r["id"] for r in conn.execute("SELECT id FROM sessions").fetchall()]
        assert ids == ["fresh"]


def test_ttl_zero_disables_expiry(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t2.db"))
    database.init_db()
    old = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()
    with database._db_connection() as conn:
        _insert_session(conn, "ancient", old)
        conn.commit()

    assert database.expire_old_sessions(0) == 0
    with database._db_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()["c"] == 1
