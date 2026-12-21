"""
Load a local `.env` into the process environment (never overriding variables already set).

Only the real entry points call this (run.py, the API, the MCP server, evals/run_evals.py), so
importing the package in tests never reads a developer's `.env`. Set AGENT4TARGET_SKIP_DOTENV=1
to turn it off entirely. Values are never printed or logged.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> bool:
    """Load `.env` (default: the repo root's). True if a file was found and read."""
    if os.environ.get("AGENT4TARGET_SKIP_DOTENV"):
        return False
    from dotenv import load_dotenv

    env_file = path or REPO_ROOT / ".env"
    if not env_file.is_file():
        return False
    return bool(load_dotenv(env_file, override=False))
