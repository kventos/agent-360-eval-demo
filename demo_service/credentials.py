"""Load the demo's OpenAI API key without exposing it in logs or Git."""

from __future__ import annotations

import os
from pathlib import Path


LOCAL_ENV_FILE = Path(__file__).resolve().parent.parent / ".env.local"


def get_openai_api_key() -> str:
    """Use the process environment, then the project's ignored local env file."""
    from_environment = os.environ.get("OPENAI_API_KEY", "").strip()
    if from_environment:
        return from_environment

    try:
        lines = LOCAL_ENV_FILE.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return ""

    for line in reversed(lines):
        name, separator, value = line.partition("=")
        if separator and name.strip() == "OPENAI_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            return value
    return ""


def has_openai_api_key() -> bool:
    """Report whether cloud mode can start without returning the key to the UI."""
    return bool(get_openai_api_key())
