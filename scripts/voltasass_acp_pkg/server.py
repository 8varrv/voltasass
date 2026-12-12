"""VoltaSASS server lifecycle management and SSE chat client.

Zero-dependency (Python 3.12 standard library only) backend used by the
VoltaSASS ACP agent. Model discovery lives in ``.model_discovery`` and
HTTP/SSE streaming lives in ``.streaming``; all previously public and
helper symbols are re-exported here for backwards compatibility.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Awaitable, Callable

from .model_discovery import (
    DEFAULT_ROOT,
    DEFAULT_START_TIMEOUT,
    DEFAULT_URL,
    _PREFERRED_MODELS,
    _allow_external,
    _env_is_one,
    _find_dflash2,
    _health_is_usable,
    _http_json,
    _inspect_health,
    _is_dir_safe,
    _is_foreign_health,
    _live_server_models,
    _preferred_default_model,
    _scan_local_models,
    _skip_autostart,
    discover_models,
    preferred_default_model,
)
from .streaming import (
    _ThinkSplitter,
    _chat_completion_worker,
    _close_connection,
    _content_to_text,
    _find_free_port,
    _format_host,
    _merge_tool_call_delta,
    _merge_usage,
    _parse_host_port,
    _parse_url,
    _partial_suffix_len,
    _port_is_free,
    _proc_has_exited,
    _proc_is_running,
    parse_host_port,
    stream_chat_completion,
)

__all__ = [
    "DEFAULT_ROOT",
    "DEFAULT_URL",
    "DEFAULT_START_TIMEOUT",
    "ServerManager",
    "discover_models",
    "preferred_default_model",
    "stream_chat_completion",
]


class ServerManager:
    """Owns (or reuses) a VoltaSASS server and streams chat completions."""

    def __init__(self, root: Path = DEFAULT_ROOT, base_url: str = DEFAULT_URL) -> None:
        self.root: Path = Path(root)
        self.base_url: str = str(base_url).rstrip("/")
        self.active_url: str = self.base_url
        self._managed_proc: subprocess.Popen | None = None
        self._managed_model: str | None = None
        # Mirror of _managed_proc under the legacy monolith name.
        self._managed_server: subprocess.Popen | None = None
        self._models_cache: list[dict[str, Any]] | None = None

    # -- model discovery -------------------------------------------------

    def _models(self) -> list[dict[str, Any]]:
        if self._models_cache is None:
            self._models_cache = discover_models(self.root, self.base_url)
        return self._models_cache

    def models(self) -> list[dict[str, Any]]:
        return self._models()

    # -- server argv ------------------------------------------------------

    def _build_server_argv(
        self,
        model_id: str,
        host: str | None = None,
        port: int | None = None,
    ) -> list[str]:
        exe_name = "voltasass-server.exe" if os.name == "nt" else "voltasass-server"
        exe = self.root / "target" / "release" / exe_name
        if not exe.is_file():
            raise RuntimeError(f"voltasass-server executable not found at {exe}")
        if host is None or port is None:
            parsed_host, parsed_port = _parse_host_port(self.base_url)
            if host is None:
                host = parsed_host
            if port is None:
                port = parsed_port

        try:
            entries = self._models()
        except Exception:
            entries = []
        entry = next((m for m in entries if m.get("id") == model_id), None)

        argv: list[str] = [str(exe), "--host", str(host), "--port", str(int(port)), "--graph"]
        max_seq = os.environ.get("VOLTASASS_MAX_SEQ", "16384").strip()
        if max_seq and max_seq != "0":
            argv.extend(["--max-seq", max_seq])
        kv_format = os.environ.get("VOLTASASS_KV_FORMAT", "").strip()
        if kv_format:
            argv.extend(["--kv-format", kv_format])
        path_value = entry.get("path") if entry else None
        kind = str(entry.get("kind") or "") if entry else ""
        if path_value and (kind == "gguf" or str(path_value).lower().endswith(".gguf")):
            argv.extend(["--gguf", str(path_value)])
            if entry and entry.get("dflash2"):
                argv.extend(["--spec-type", "dflash2", "--dflash2", str(entry["dflash2"])])
        elif path_value and (kind == "dense" or Path(str(path_value)).is_dir()):
            argv.extend(["--model", str(path_value)])
            if entry and entry.get("vpack"):
                argv.extend(["--load-vpack", str(entry["vpack"])])
        else:
            raise RuntimeError(
                f"Cannot auto-start VoltaSASS for unknown model '{model_id}'"
            )
        return argv

    _build_argv = _build_server_argv

    # -- health helpers ---------------------------------------------------

    async def _inspect_async(self, base_url: str) -> Any:
        health = await asyncio.to_thread(_inspect_health, base_url)
        if inspect.isawaitable(health):
            health = await health
        return health

    async def _existing_server_serves_model(self, health: Any, model_id: str) -> bool:
        try:
            live = await asyncio.to_thread(_live_server_models, self.base_url)
        except Exception:
            live = []
        if live:
            return model_id in live
        if isinstance(health, dict):
            model_name = health.get("model")
            if isinstance(model_name, str) and model_name:
                return model_name == model_id
        # A healthy VoltaSASS server with no model identification (e.g.
        # a minimal mock): reuse it, matching legacy behaviour.
        return True

    # -- lifecycle ----------------------------------------------------------

    async def ensure_ready(self, model_id: str, cancel: asyncio.Event) -> str:
        """Return a URL serving *model_id*, auto-starting a server if needed."""

        if _skip_autostart():
            return self.active_url
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError()

        proc = self._managed_proc
        if proc is not None:
            if _proc_is_running(proc):
                if self._managed_model == model_id:
                    health = await self._inspect_async(self.active_url)
                    if _health_is_usable(health):
                        return self.active_url
                    self.shutdown()
                else:
                    self.shutdown()
            else:
                self._managed_proc = None
                self._managed_server = None
                self._managed_model = None
                self.active_url = self.base_url

        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError()

        # Reuse an already-running VoltaSASS server on the configured
        # URL when it is serving the requested model and is not a
        # foreign service squatting on the port.
        health = await self._inspect_async(self.base_url)
        if _health_is_usable(health) and await self._existing_server_serves_model(
            health, model_id
        ):
            self.active_url = self.base_url
            return self.base_url

        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError()

        scheme, host, port = _parse_url(self.base_url)
        chosen_port = _find_free_port(host, port)
        url_host = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
        new_url = f"{scheme}://{_format_host(url_host)}:{chosen_port}"

        argv = self._build_server_argv(model_id, host, chosen_port)

        log_dir = self.root / ".voltasass-acp"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_handle = (log_dir / "server.log").open("ab")
        try:
            creationflags = 0
            if os.name == "nt":
                creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)
            popen_kwargs: dict[str, Any] = {
                "cwd": str(self.root),
                "stdin": subprocess.DEVNULL,
                "stdout": log_handle,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = creationflags
            managed = subprocess.Popen(argv, **popen_kwargs)
        finally:
            try:
                log_handle.close()
            except Exception:
                pass

        self._managed_proc = managed  # type: ignore[assignment]
        self._managed_server = managed  # type: ignore[assignment]
        self._managed_model = model_id
        self.active_url = new_url

        deadline = time.monotonic() + float(DEFAULT_START_TIMEOUT)
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                self.shutdown()
                raise asyncio.CancelledError()
            health = await self._inspect_async(new_url)
            if _health_is_usable(health):
                return new_url
            if _proc_has_exited(managed):
                code = getattr(managed, "returncode", None)
                raise RuntimeError(
                    f"voltasass-server exited early with code {code}"
                )
            if cancel is not None and cancel.is_set():
                self.shutdown()
                raise asyncio.CancelledError()
            try:
                await asyncio.wait_for(cancel.wait(), timeout=0.5)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            except Exception:
                await asyncio.sleep(0.1)

        self.shutdown()
        raise RuntimeError(
            f"Timed out waiting for voltasass-server at {new_url} "
            f"(after {float(DEFAULT_START_TIMEOUT)}s)"
        )

    async def stream_chat_completion(
        self,
        *,
        base_url: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        cancel: asyncio.Event,
        on_thought: Callable[[str], Awaitable[None]] | None = None,
        on_text: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        return await stream_chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            cancel=cancel,
            on_thought=on_thought,
            on_text=on_text,
        )

    def shutdown(self) -> None:
        """Terminate the managed server process cleanly, if running."""

        proc: Any = self._managed_proc if self._managed_proc is not None else self._managed_server
        if proc is None:
            self._managed_model = None
            return
        try:
            if not _proc_has_exited(proc):
                try:
                    proc.terminate()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            if self._managed_proc is proc:
                self._managed_proc = None
            if self._managed_server is proc:
                self._managed_server = None
            self._managed_model = None
            self.active_url = self.base_url
