#!/usr/bin/env python3
"""CLI entrypoint for skills/cinematic-restyle/scripts/vfx_tools.py.

Delegates directly to backend/app/vfx_tools.py so there is a single source of truth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[3] / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.vfx_tools import VERSION, main  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps(dict(version=VERSION, ok=False, error=type(exc).__name__, message=str(exc))))
        sys.exit(2)
