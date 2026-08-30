"""Small durable run logger used before the full logging stack is available."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path


def append_run_log(path: str | Path, message: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with destination.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f"{timestamp} {message}\n")
        stream.flush()
        os.fsync(stream.fileno())
