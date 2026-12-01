"""Bound the synthetic files saved for download during the live demo."""

from __future__ import annotations

import time
from pathlib import Path
from threading import Lock


MAX_FILES = 48
MAX_AGE_SECONDS = 24 * 60 * 60
_WRITE_LOCK = Lock()


def save_demo_file(directory: Path, run_id: str, content: str) -> Path:
    with _WRITE_LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{run_id}.txt"
        target.write_text(content, encoding="utf-8")
        now = time.time()
        existing = sorted(
            (path for path in directory.glob("*.txt") if path != target),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for index, path in enumerate(existing):
            if index >= MAX_FILES - 1 or now - path.stat().st_mtime > MAX_AGE_SECONDS:
                path.unlink(missing_ok=True)
        return target
