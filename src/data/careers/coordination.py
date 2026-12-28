"""Local coordination only. The immutable decision files remain authoritative."""
import os
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from secrets import token_urlsafe

LEASE_SECONDS = 900


class Conflict(Exception):
    """The stage or its owner changed since the client last read it."""


@contextmanager
def transaction(root: Path, name="claims"):
    directory = root / ".cache"
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / f"{name}.sqlite3", timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if name == "claims":
            db.execute("""CREATE TABLE IF NOT EXISTS leases (
                split TEXT, id TEXT, stage TEXT, reviewer TEXT, token TEXT, expires REAL,
                PRIMARY KEY(split, id))""")
        yield db


def active(root, split):
    path = root / ".cache/claims.sqlite3"
    if not path.exists():
        return {}
    with transaction(root) as db:
        return dict(db.execute("SELECT id, stage FROM leases WHERE split=? AND expires>?",
                               (split, time.time())))


def reserve(db, split, rid, stage, reviewer, token=None, release=False):
    """Acquire, renew or release. A reviewer ID alone cannot resume another tab's lease."""
    now = time.time()
    row = db.execute("SELECT stage, reviewer, token FROM leases WHERE split=? AND id=? AND expires>?",
                     (split, rid, now)).fetchone()
    if token is not None:
        if row != (stage, reviewer, token):
            raise Conflict("Claim expired or changed. Reload the queue.")
    elif release or (row and row[0] == stage):
        raise Conflict("This stage is already claimed.")
    if release:
        db.execute("DELETE FROM leases WHERE split=? AND id=?", (split, rid))
        return {"released": True}
    token = token or token_urlsafe(32)
    db.execute("INSERT OR REPLACE INTO leases VALUES (?,?,?,?,?,?)",
               (split, rid, stage, reviewer, token, now + LEASE_SECONDS))
    return {"claim_token": token, "expires_at": now + LEASE_SECONDS}


def publish(path: Path, payload: str, *, exclusive=False):
    """Readers see complete files. Never replace an existing ledger event."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False,
                                     mode="w", encoding="utf8", newline="\n") as out:
        temp = Path(out.name)
        try:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if exclusive:
            # Windows rename fails on collision. POSIX rename would overwrite.
            (os.rename if os.name == "nt" else os.link)(temp, path)
        else:
            for attempt in range(6):
                try:
                    os.replace(temp, path)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    time.sleep(.02 * (attempt + 1))
    finally:
        temp.unlink(missing_ok=True)
