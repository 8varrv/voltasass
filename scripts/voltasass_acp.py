"""Zero-dependency ACP v1 stdio entry point for VoltaSASS.

Launch directly (no venv, no third-party packages required):

    python D:\\SASS\\scripts\\voltasass_acp.py

Speaks ACP v1 JSON-RPC 2.0 over stdio (NDJSON) -- see
``voltasass_acp_pkg.protocol`` and ``voltasass_acp_pkg.agent``.
Diagnostics go to stderr; stdout carries only JSON-RPC frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from voltasass_acp_pkg.agent import main

if __name__ == "__main__":
    main()
