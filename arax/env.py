"""Environment loading: a .env file next to the state directory, keys never in the repo.

Values are read into os.environ and never printed. A variable already set in
the real environment always wins, so a stale .env cannot shadow a live key.
"""

from __future__ import annotations

import os
from typing import Any


def parse_env_text(text: str) -> dict[str, str]:
    """KEY=VALUE lines; blanks and #comments skipped; surrounding quotes stripped."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def load_env_file(path: str | None = None, environ: Any = None) -> list[str]:
    """Load a .env file into the environment. Returns the names it set.

    Missing file is not an error: Arax also runs on plain environment variables.
    """
    environ = environ if environ is not None else os.environ
    path = path or environ.get("ARAX_ENV_FILE") or ".env"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return []
    loaded: list[str] = []
    for key, value in parse_env_text(text).items():
        if key not in environ:
            environ[key] = value
            loaded.append(key)
    return loaded


def env_str(environ: dict[str, str], name: str, default: str = "") -> str:
    return (environ.get(name) or default).strip()


def env_float(environ: dict[str, str], name: str, default: float) -> float:
    try:
        return float(environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def env_int(environ: dict[str, str], name: str, default: int) -> int:
    try:
        return int(environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def env_bool(environ: dict[str, str], name: str, default: bool = False) -> bool:
    raw = (environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")
