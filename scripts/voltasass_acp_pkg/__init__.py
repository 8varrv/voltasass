"""VoltaSASS ACP v1 stdio agent package (zero external dependencies).

This package is intentionally side-effect free on import: importing
``voltasass_acp_pkg.protocol`` must not drag in the agent/server/tools
modules.  Public names are loaded lazily via ``__getattr__``.
"""

from __future__ import annotations

__all__ = [
    "JsonRpcError",
    "StdioTransport",
    "VoltaSassAcpAgent",
    "main",
]

__version__ = "0.2.0"


def __getattr__(name: str):
    if name in ("JsonRpcError", "StdioTransport"):
        from . import protocol

        return getattr(protocol, name)
    if name == "VoltaSassAcpAgent":
        from .agent import VoltaSassAcpAgent

        return VoltaSassAcpAgent
    if name == "main":
        from .agent import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
