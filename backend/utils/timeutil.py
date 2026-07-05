"""Timestamp helpers.

Single source of truth for "now" strings so every timestamp written anywhere
(DB rows, message envelopes, events) has the SAME format. Uses timezone-aware
UTC (`datetime.now(timezone.utc)`) rather than the deprecated `utcnow()`.

Note on format: the ISO string carries a `+00:00` offset. SQLite compares the
TEXT columns lexicographically, which stays correct against pre-existing naive
timestamps (no offset) except at same-second granularity — irrelevant for the
day-scale comparisons we make (e.g. the session-expiry cutoff).
"""

from datetime import datetime, timezone


def iso_utc() -> str:
    """Current UTC time as an ISO-8601 string (e.g. '2026-07-05T12:34:56.789+00:00')."""
    return datetime.now(timezone.utc).isoformat()
