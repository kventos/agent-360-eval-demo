"""Bound the synthetic files saved for download during the live demo."""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit


MAX_FILES = 48
MAX_AGE_SECONDS = 24 * 60 * 60
SOURCE_DOWNLOADS = Path(__file__).parent / "data" / "source-downloads"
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


def download_source_file(
    download_url: str,
    run_id: str,
    source_directory: Path,
    target_directory: Path,
    expected_sha256: str,
) -> Path:
    """Resolve an allowlisted synthetic link and stage its verified bytes.

    The demo does not perform an HTTP request: the URL points to the same
    synthetic blob store that the browser's download endpoint serves. This
    keeps the agent's file-space separate from the source service's storage.
    """
    if not re.fullmatch(r"[a-f0-9]{12}", run_id):
        raise ValueError("Некорректный ID скачиваемого файла")
    if not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ValueError("Некорректный SHA-256 скачиваемого файла")
    parsed = urlsplit(download_url)
    if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
            or parsed.path != f"/api/source-files/{run_id}"):
        raise ValueError("Ссылка не относится к разрешённому источнику")

    source = source_directory / f"{run_id}.txt"
    if source.is_symlink():
        raise ValueError("Ссылка вместо исходного файла запрещена")
    raw = source.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise ValueError("SHA-256 скачанного файла не совпал")
    return save_demo_file(target_directory, run_id, raw.decode("utf-8"))
