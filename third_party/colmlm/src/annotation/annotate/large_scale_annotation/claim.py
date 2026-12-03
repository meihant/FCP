"""File-based claim protocol to coordinate ownership of a task directory
between the slurm manager and local consumers.

A claim is a JSON file at ``<task_dir>/claim.json`` with an owner, a start
time, and a heartbeat timestamp. Claims older than ``STALE_CLAIM_AGE_SECONDS``
(by heartbeat) are considered stale and can be taken over.

Atomicity is provided by creating the file with ``O_EXCL`` semantics
(``open(..., 'x')``), which is atomic on POSIX filesystems.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from loguru import logger


CLAIM_FILENAME = "claim.json"
STALE_CLAIM_AGE_SECONDS = 300


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(value: str) -> datetime:
    """Parse an ISO-8601 timestamp, assuming UTC if no tzinfo is present."""
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _write_claim_atomic(claim_file: Path, owner: str) -> bool:
    """Attempt to atomically create a new claim file. Returns True on success."""
    now = _now_iso()
    data = {"owner": owner, "started_at": now, "heartbeat": now}
    try:
        # 'x' mode opens with O_EXCL, failing if the file already exists.
        with claim_file.open("x") as f:
            json.dump(data, f)
        return True
    except FileExistsError:
        return False


def read_claim(task_dir: Path) -> Optional[dict]:
    """Read the claim file for a task directory, or None if missing/unreadable."""
    claim_file = task_dir / CLAIM_FILENAME
    if not claim_file.exists():
        return None
    try:
        with claim_file.open("r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def is_claim_fresh(claim: dict, max_age_seconds: float) -> bool:
    """Return True if the claim's heartbeat is within ``max_age_seconds`` of now."""
    heartbeat = claim.get("heartbeat")
    if heartbeat is None:
        return False
    try:
        hb_dt = _parse_iso(heartbeat)
    except ValueError:
        return False
    age = (datetime.now(timezone.utc) - hb_dt).total_seconds()
    return age <= max_age_seconds


def has_fresh_claim(task_dir: Path, max_age_seconds: float = STALE_CLAIM_AGE_SECONDS) -> bool:
    claim = read_claim(task_dir)
    if claim is None:
        return False
    return is_claim_fresh(claim, max_age_seconds)


def try_claim_task(
        task_dir: Path,
        owner: str,
        max_age_seconds: float = STALE_CLAIM_AGE_SECONDS,
) -> bool:
    """Atomically claim a task directory for ``owner``.

    Returns True if the claim was acquired. If an existing claim is fresh,
    returns False. If an existing claim is stale, deletes it and retries once.
    """
    task_dir.mkdir(parents=True, exist_ok=True)
    claim_file = task_dir / CLAIM_FILENAME

    if _write_claim_atomic(claim_file, owner):
        return True

    # Claim file already exists — check if it is stale.
    existing = read_claim(task_dir)
    if existing is not None and is_claim_fresh(existing, max_age_seconds):
        return False

    # Stale (or unreadable): remove and retry once.
    logger.info(f"Removing stale/unreadable claim at {claim_file}")
    try:
        claim_file.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"Failed to remove stale claim {claim_file}: {e}")
        return False

    return _write_claim_atomic(claim_file, owner)


def refresh_heartbeat(task_dir: Path) -> None:
    """Update the ``heartbeat`` field on the claim file (read-modify-write)."""
    claim_file = task_dir / CLAIM_FILENAME
    if not claim_file.exists():
        return
    try:
        with claim_file.open("r") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to read claim for heartbeat refresh: {e}")
        return
    data["heartbeat"] = _now_iso()
    try:
        with claim_file.open("w") as f:
            json.dump(data, f)
    except OSError as e:
        logger.warning(f"Failed to write heartbeat refresh: {e}")


def release_claim(task_dir: Path) -> None:
    """Delete the claim file, tolerating missing files."""
    claim_file = task_dir / CLAIM_FILENAME
    try:
        claim_file.unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"Failed to release claim {claim_file}: {e}")
