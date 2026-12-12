"""VoltaSassAcpAgent: ACP v1 agent core over the stdlib JSON-RPC transport.

Zero external dependencies. Model serving is delegated to ``.server``
(``ServerManager``), tools to ``.tools``, pure normalization/dispatch helpers
to ``.agent_helpers``, and session/model/tool helpers to ``.agent_session``;
this module owns the ACP method surface, permission gating, and prompt loop.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import signal
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent_helpers import (
    AGENT_NAME,
    AGENT_TITLE,
    AGENT_VERSION,
    MODES,
    SYSTEM_PROMPT,
    _MAX_RAW_OUTPUT_CHARS,
    _MAX_RESOURCE_CHARS,
    _MODE_IDS,
    _THINK_RE,
    _auto_approve_env,
    _env_int,
    _extract_prompt_text,
    _invoke,
    _is_mutating,
    _log,
    _maybe_await,
    _message_text,
    _normalize_completion,
    _normalize_tool_call,
    _normalize_tool_result,
    _now_iso,
    _resolve_link_path,
    _semantic_kwargs,
    _sig_params,
    _split_thinking,
    _text_from_content,
    _usage_tuple,
)
from .agent_session import _AgentSessionMixin
from .protocol import JsonRpcError, StdioTransport
from .server import (
    DEFAULT_ROOT,
    DEFAULT_URL,
    ServerManager,
    discover_models,
    preferred_default_model,
)
from .tools import (
    MUTATING_TOOLS,
    TOOL_DEFINITIONS,
    TOOL_KINDS,
    execute_tool,
    tool_locations,
    tool_title,
)

__all__ = [
    "VoltaSassAcpAgent",
    "VoltaSASSAcpAgent",
    "MODES",
    "SYSTEM_PROMPT",
    "main",
    "amain",
]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class VoltaSassAcpAgent(_AgentSessionMixin):
    """ACP v1 stdio agent backed by local VoltaSASS (voltasass-server.exe)."""

    def __init__(
        self,
        root: Any = DEFAULT_ROOT,
        base_url: Any = DEFAULT_URL,
        transport: Any = None,
        server_manager: Any = None,
    ) -> None:
        self.root = Path(root) if root is not None else Path(DEFAULT_ROOT)
        self.base_url = str(base_url or DEFAULT_URL).rstrip("/")
        state_env = os.environ.get("VOLTASASS_STATE_DIR", "").strip()
        if state_env:
            self.state_dir = Path(state_env)
        else:
            self.state_dir = self.root / ".voltasass-acp" / "sessions"
        self.transport = transport
        self.conn = transport
        self.server_manager = server_manager if server_manager is not None else self._create_server_manager()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.cancel_events: dict[str, asyncio.Event] = {}
        self.client_capabilities: dict[str, Any] = {}
        self.client_info: dict[str, Any] = {}
        self._models_cache: list[dict[str, Any]] | None = None
        self._shutdown_done = False
        # URL actually serving the model (ensure_ready may auto-start the
        # server on a different port and returns that URL).
        self._active_url: str = self.base_url

    # -- construction helpers -------------------------------------------------

    def _create_server_manager(self) -> Any:
        root, base_url = self.root, self.base_url
        built = _semantic_kwargs(
            ServerManager,
            [
                ("root", ["root", "root_path", "workspace", "workspace_root", "base_path"], root),
                ("base_url", ["base_url", "url", "server_url", "endpoint"], base_url),
            ],
        )
        if built is not None:
            args, kwargs = built
            try:
                return ServerManager(*args, **kwargs)
            except Exception:
                _log("ServerManager semantic construction failed; trying fallbacks:\n" + traceback.format_exc())
        elif _sig_params(ServerManager) is not None and not _sig_params(ServerManager):  # type: ignore[arg-type]
            return ServerManager()
        for attempt in ((root, base_url), (root,), (base_url,), ()):
            try:
                return ServerManager(*attempt)  # type: ignore[operator]
            except TypeError:
                continue
        _log("could not construct ServerManager:\n" + traceback.format_exc())
        # Last resort: let the natural TypeError surface at construction.
        return ServerManager(root, base_url)  # type: ignore[operator]

    # -- transport binding ------------------------------------------------------

    def attach_transport(self, transport: Any) -> None:
        self.transport = transport
        self.conn = transport
        self.register_handlers(transport)

    bind = attach_transport
    on_connect = attach_transport
    set_transport = attach_transport

    def register_handlers(self, transport: Any = None) -> None:
        target = transport if transport is not None else self.transport
        if target is None:
            return
        register = getattr(target, "register", None) or getattr(target, "set_handler", None) or getattr(target, "on", None)
        if register is None:
            return
        mapping = {
            "initialize": self.initialize,
            "authenticate": self.authenticate,
            "session/new": self.new_session,
            "session/load": self.load_session,
            "session/list": self.list_sessions,
            "session/prompt": self.prompt,
            "session/cancel": self.cancel,
            "session/set_config_option": self.set_config_option,
            "session/set_model": self.set_model,
            "session/set_mode": self.set_mode,
        }
        for method, handler in mapping.items():
            try:
                register(method, handler)
            except Exception:
                _log(f"failed to register handler {method}:\n" + traceback.format_exc())

    def _get_transport(self) -> Any:
        return self.transport if self.transport is not None else self.conn

    async def _transport_notify(self, method: str, params: Any, *, session_id: str | None = None, update: Any = None) -> None:
        transport = self._get_transport()
        if transport is None:
            return
        send_notification = getattr(transport, "send_notification", None)
        if callable(send_notification):
            await _maybe_await(send_notification(method, params))
            return
        notify = getattr(transport, "notify", None)
        if callable(notify):
            await _maybe_await(notify(method, params))
            return
        if method == "session/update" and session_id is not None:
            session_update = getattr(transport, "session_update", None)
            if callable(session_update):
                try:
                    await _maybe_await(session_update(session_id, update))
                except TypeError:
                    await _maybe_await(session_update(params))
                return
        _log(f"transport has no notify capability for {method!r}")

    async def _emit_update(self, session_id: str, update: dict[str, Any]) -> None:
        await self._transport_notify(
            "session/update",
            {"sessionId": session_id, "update": update},
            session_id=session_id,
            update=update,
        )

    # Public alias used by some embedders/tests.
    session_update = _emit_update
    emit_update = _emit_update


    # -- server manager helpers -------------------------------------------------------

    async def _ensure_ready(self, model_id: str, cancel: asyncio.Event) -> Any:
        """Call ensure_ready(model_id, cancel); remember the serving URL.

        The real ServerManager returns the URL actually serving the model
        (it may auto-start on a free port) and also exposes it as
        ``active_url``.  Returns whatever the manager returned (or None).
        """
        ensure_ready = getattr(self.server_manager, "ensure_ready", None)
        if not callable(ensure_ready):
            return None
        canonical = [
            ("model_id", ["model_id", "model", "modelId", "model_name"], model_id),
            ("cancel", ["cancel", "cancel_event", "cancelEvent", "stop_event"], cancel),
        ]
        params = _sig_params(ensure_ready)
        named = [
            p
            for p in (params or [])
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if params is not None and not named:
            result = await _maybe_await(ensure_ready(model_id, cancel))
        elif params is not None and len(named) == 1:
            result = await _invoke(ensure_ready, canonical, [model_id])
        elif params is not None and len(named) == 0:
            result = await _maybe_await(ensure_ready())
        else:
            # Spec form first when arity allows: ensure_ready(model_id, cancel).
            # _invoke maps by parameter name when a named signature exists.
            result = await _invoke(ensure_ready, canonical, [model_id, cancel])
        if isinstance(result, str) and result:
            self._active_url = result.rstrip("/")
        else:
            active = getattr(self.server_manager, "active_url", None)
            if isinstance(active, str) and active:
                self._active_url = active.rstrip("/")
        return result

    async def _stream_chat(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        cancel: asyncio.Event,
        on_thought: Any,
        on_text: Any,
        streamed_flag: dict[str, bool],
    ) -> Any:
        stream_fn = getattr(self.server_manager, "stream_chat_completion", None)
        if not callable(stream_fn):
            raise RuntimeError("ServerManager.stream_chat_completion is not available")
        # The real ServerManager.stream_chat_completion is keyword-only and
        # requires base_url + model + max_tokens.  Semantic mapping below
        # only passes parameters the target actually declares.
        active_url = getattr(self.server_manager, "active_url", None)
        if not (isinstance(active_url, str) and active_url):
            active_url = self._active_url or self.base_url
        max_tokens = _env_int("VOLTASASS_MAX_TOKENS", 2048)
        canonical = [
            ("base_url", ["base_url", "url", "server_url", "endpoint"], str(active_url).rstrip("/")),
            ("model_id", ["model_id", "model", "modelId", "model_name"], model_id),
            ("messages", ["messages", "history", "chat_messages"], messages),
            ("tools", ["tools", "tool_definitions", "toolDefinitions", "definitions"], TOOL_DEFINITIONS),
            ("max_tokens", ["max_tokens", "maxTokens"], max_tokens),
            ("cancel", ["cancel", "cancel_event", "cancelEvent", "cancellation_event", "stop_event"], cancel),
            ("on_thought", ["on_thought", "on_thinking", "on_reasoning", "thought_callback", "thinking_callback"], on_thought),
            ("on_text", ["on_text", "on_message", "on_content", "on_delta", "text_callback", "content_callback"], on_text),
        ]
        params = _sig_params(stream_fn)
        named = [
            p
            for p in (params or [])
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        if params is not None and not named:
            # *args/**kwargs (mock): idiomatic hybrid form.
            attempts.append(
                (
                    (model_id, messages),
                    {"tools": TOOL_DEFINITIONS, "cancel": cancel, "on_thought": on_thought, "on_text": on_text},
                )
            )
        else:
            built = _semantic_kwargs(stream_fn, canonical)
            if built is not None:
                attempts.append(built)
            attempts.append(
                (
                    (model_id, messages),
                    {"tools": TOOL_DEFINITIONS, "cancel": cancel, "on_thought": on_thought, "on_text": on_text},
                )
            )
            attempts.append(
                (
                    (),
                    {
                        "base_url": str(active_url).rstrip("/"),
                        "model_id": model_id,
                        "model": model_id,
                        "messages": messages,
                        "tools": TOOL_DEFINITIONS,
                        "max_tokens": max_tokens,
                        "cancel": cancel,
                        "on_thought": on_thought,
                        "on_text": on_text,
                    },
                )
            )
            attempts.append(((model_id, messages, TOOL_DEFINITIONS, cancel, on_thought, on_text), {}))
        last_exc: TypeError | None = None
        for i, (args, kwargs) in enumerate(attempts):
            try:
                return await _maybe_await(stream_fn(*args, **kwargs))
            except TypeError as exc:
                last_exc = exc
                if streamed_flag.get("any"):
                    raise
                if i == len(attempts) - 1:
                    raise
                _log(f"stream_chat_completion attempt {i + 1} rejected ({exc}); trying next form")
                continue
        if last_exc is not None:  # pragma: no cover
            raise last_exc
        raise RuntimeError("stream_chat_completion failed")  # pragma: no cover

    async def _request_permission(
        self,
        *,
        session_id: str,
        tool_call_id: str,
        title: str,
        kind: str,
        args_obj: dict[str, Any],
        locations: list[dict[str, Any]],
        cancel: asyncio.Event,
    ) -> str:
        """Return the selected optionId, or 'cancelled'/'reject_once'."""
        transport = self._get_transport()
        if transport is None:
            return "reject_once"
        params = {
            "sessionId": session_id,
            "toolCall": {
                "toolCallId": tool_call_id,
                "title": title,
                "kind": kind,
                "status": "pending",
                "locations": locations,
                "rawInput": args_obj,
            },
            "options": [
                {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                {"optionId": "allow_always", "name": "Allow always", "kind": "allow_always"},
                {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
            ],
        }
        timeout_env = os.environ.get("VOLTASASS_PERMISSION_TIMEOUT", "").strip()
        timeout: float | None = None
        if timeout_env:
            try:
                timeout = float(timeout_env)
            except ValueError:
                timeout = None

        request_fn = None
        for attr in ("send_request", "request", "call"):
            candidate = getattr(transport, attr, None)
            if callable(candidate):
                request_fn = candidate
                break
        if request_fn is None:
            for attr in ("session_request_permission", "request_permission"):
                candidate = getattr(transport, attr, None)
                if callable(candidate):
                    request_fn = candidate
                    break
        if request_fn is None:
            return "reject_once"

        async def _do_request() -> Any:
            params_sig = _sig_params(request_fn)
            if params_sig is not None and len(params_sig) >= 3 and timeout is not None:
                return await _maybe_await(request_fn("session/request_permission", params, timeout))
            if params_sig is not None and any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params_sig) and len(params_sig) <= 2 and timeout is not None:
                try:
                    return await _maybe_await(request_fn("session/request_permission", params, timeout=timeout))
                except TypeError:
                    return await _maybe_await(request_fn("session/request_permission", params))
            return await _maybe_await(request_fn("session/request_permission", params))

        request_task = asyncio.create_task(_do_request())
        cancel_task = asyncio.create_task(cancel.wait())
        try:
            done, _pending = await asyncio.wait(
                {request_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if cancel_task in done and request_task not in done:
                request_task.cancel()
                await asyncio.gather(request_task, return_exceptions=True)
                return "cancelled"
        except asyncio.CancelledError:
            request_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(request_task, cancel_task, return_exceptions=True)
            raise
        finally:
            if not cancel_task.done():
                cancel_task.cancel()
        try:
            result = await request_task
        except JsonRpcError as err:
            _log(f"session/request_permission returned error {err.code}: {err.message}")
            if err.code == METHOD_NOT_FOUND_CODE:
                return "method_not_found"
            return "reject_once"
        except (asyncio.TimeoutError, TimeoutError):
            _log("session/request_permission timed out; rejecting")
            return "reject_once"
        except asyncio.CancelledError:
            return "cancelled"
        except Exception:
            _log("session/request_permission failed:\n" + traceback.format_exc())
            return "reject_once"

        if isinstance(result, dict):
            outcome = result.get("outcome")
            if isinstance(outcome, dict):
                if outcome.get("outcome") == "cancelled":
                    return "cancelled"
                option = outcome.get("optionId") or outcome.get("option_id") or outcome.get("selected")
                if isinstance(option, str) and option:
                    return option
                inner = outcome.get("outcome")
                if isinstance(inner, str) and inner:
                    return inner
            for key in ("optionId", "option_id", "selected", "outcome"):
                v = result.get(key)
                if isinstance(v, str) and v:
                    return v
        elif isinstance(result, str) and result:
            return result
        # Unrecognised shape: reject safely.
        _log(f"unrecognised permission outcome shape: {result!r}")
        return "reject_once"

    # -- ACP methods ----------------------------------------------------------------------

    async def initialize(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        client_capabilities: Any = None
        client_info: Any = None
        if isinstance(params, dict):
            client_capabilities = params.get("clientCapabilities") or params.get("client_capabilities")
            client_info = params.get("clientInfo") or params.get("client_info")
        elif isinstance(params, int):
            pass  # protocolVersion positional (legacy direct-call style)
        else:
            client_capabilities = kwargs.get("client_capabilities") or kwargs.get("clientCapabilities")
            client_info = kwargs.get("client_info") or kwargs.get("clientInfo")
        if client_capabilities is None:
            client_capabilities = kwargs.get("client_capabilities") or kwargs.get("clientCapabilities")
        if isinstance(client_capabilities, dict):
            self.client_capabilities = client_capabilities
        elif client_capabilities is not None and hasattr(client_capabilities, "__dict__"):
            try:
                self.client_capabilities = dict(vars(client_capabilities))
            except Exception:
                self.client_capabilities = {}
        else:
            if not isinstance(self.client_capabilities, dict):
                self.client_capabilities = {}
        if isinstance(client_info, dict):
            self.client_info = client_info
        return {
            "protocolVersion": 1,
            "agentInfo": {"name": AGENT_NAME, "title": AGENT_TITLE, "version": AGENT_VERSION},
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {"image": False, "audio": False, "embeddedContext": True},
                "mcpCapabilities": {"http": False, "sse": False},
                "sessionCapabilities": {"list": {}},
            },
            "authMethods": [],
        }

    async def authenticate(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    def _extract_cwd(self, params: dict[str, Any]) -> str:
        cwd = params.get("cwd") or params.get("workingDirectory") or params.get("workspace")
        return str(cwd) if cwd else str(self.root)

    async def new_session(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if isinstance(params, str):
            merged: dict[str, Any] = {"cwd": params}
        elif isinstance(params, dict):
            merged = dict(params)
        else:
            merged = {}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        cwd = self._extract_cwd(merged)
        mcp_servers = merged.get("mcpServers") or merged.get("mcp_servers") or []
        models = self._models()
        model_id = self._preferred_model(models)
        session_id = f"vsass_{uuid.uuid4().hex[:16]}"
        session = self._new_runtime_session(session_id, cwd, model_id, "code", mcp_servers)
        self.sessions[session_id] = session
        self._save_session(session_id)
        return {
            "sessionId": session_id,
            "configOptions": self._config_options(model_id, "code"),
            "models": self._models_payload(model_id),
            "modes": self._modes_payload("code"),
        }

    async def load_session(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Support dict form (wire) and legacy (cwd, session_id) positional form.
        merged: dict[str, Any] = {}
        if isinstance(params, dict):
            merged = dict(params)
        elif isinstance(params, str) and args and isinstance(args[0], str):
            merged = {"cwd": params, "sessionId": args[0]}
        elif isinstance(params, str):
            merged = {"sessionId": params}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        session_id = merged.get("sessionId") or merged.get("session_id") or merged.get("id")
        if not session_id or not isinstance(session_id, str):
            raise JsonRpcError.invalid_params({"message": "sessionId is required"})
        cwd = merged.get("cwd") or merged.get("workingDirectory")
        saved = self._load_saved_session(session_id)
        if saved is None:
            session = self._new_runtime_session(
                session_id,
                str(cwd) if cwd else str(self.root),
                self._preferred_model(self._models()),
                "code",
                merged.get("mcpServers") or [],
            )
        else:
            session = self._runtime_from_saved(saved, session_id=session_id, cwd=str(cwd) if cwd else None)
        self.sessions[session_id] = session
        self._save_session(session_id)
        # Replay history BEFORE returning.
        for msg in list(session.get("messages", [])):
            role = msg.get("role")
            if role == "user":
                text = _message_text(msg.get("content"))
                if text:
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "user_message_chunk",
                            "content": {"type": "text", "text": text},
                        },
                    )
            elif role == "assistant":
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                raw_content = _message_text(msg.get("content"))
                thought_inline, visible = _split_thinking(raw_content) if "<think>" in raw_content else ("", raw_content)
                thought_parts = [t for t in (str(reasoning).strip(), thought_inline) if t]
                if thought_parts:
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": "\n\n".join(thought_parts)},
                        },
                    )
                if visible:
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": visible},
                        },
                    )
        return {
            "configOptions": self._config_options(session["model"], session["mode"]),
            "models": self._models_payload(session["model"]),
            "modes": self._modes_payload(session["mode"]),
        }

    async def list_sessions(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = dict(params) if isinstance(params, dict) else {}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        cwd_filter = merged.get("cwd") or merged.get("workingDirectory")
        entries: dict[str, dict[str, Any]] = {}
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        if self.state_dir.is_dir():
            for path in self.state_dir.glob("*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                sid = str(data.get("sessionId") or data.get("session_id") or data.get("id") or path.stem)
                messages = data.get("messages") if isinstance(data.get("messages"), list) else []
                title = data.get("title")
                if not isinstance(title, str) or not title or title == "New session":
                    derived = self._derive_title(messages)
                    title = derived if derived != "New session" else (title if isinstance(title, str) and title else "New session")
                updated_at = data.get("updatedAt") or data.get("updated_at")
                if not updated_at:
                    try:
                        updated_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
                    except OSError:
                        updated_at = _now_iso()
                entries[sid] = {
                    "sessionId": sid,
                    "cwd": str(data.get("cwd") or ""),
                    "title": title,
                    "updatedAt": str(updated_at),
                }
        # Merge live (in-memory) sessions, which are authoritative.
        for sid, session in self.sessions.items():
            entries[sid] = {
                "sessionId": sid,
                "cwd": str(session.get("cwd") or ""),
                "title": str(session.get("title") or "New session"),
                "updatedAt": str(session.get("updated_at") or _now_iso()),
            }
        sessions = list(entries.values())
        if cwd_filter:
            def _norm(p: str) -> str:
                try:
                    return os.path.normcase(str(Path(p).resolve()))
                except Exception:
                    return os.path.normcase(p)

            wanted = _norm(str(cwd_filter))
            sessions = [s for s in sessions if _norm(s["cwd"]) == wanted]
        sessions.sort(key=lambda s: s["updatedAt"], reverse=True)
        return {"sessions": sessions}

    async def set_config_option(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if isinstance(params, dict):
            merged = dict(params)
        elif isinstance(params, str) and len(args) >= 2:
            # Legacy direct-call form: (config_id, session_id, value)
            merged = {"configId": params, "sessionId": args[0], "value": args[1]}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        # snake_case legacy kwargs
        if "config_id" in merged and "configId" not in merged:
            merged["configId"] = merged.pop("config_id")
        if "session_id" in merged and "sessionId" not in merged:
            merged["sessionId"] = merged.pop("session_id")
        session_id, session = self._require_session(merged)
        config_id = merged.get("configId") or merged.get("id") or merged.get("config_id")
        value = merged.get("value")
        if config_id == "model":
            if not isinstance(value, str) or not value:
                raise JsonRpcError.invalid_params({"message": "Model config value must be a string"})
            valid_ids = {m["id"] for m in self._models()}
            if valid_ids and value not in valid_ids:
                raise JsonRpcError.invalid_params({"message": f"Unknown VoltaSASS model: {value}"})
            session["model"] = value
        elif config_id == "mode":
            if not isinstance(value, str) or value not in _MODE_IDS:
                raise JsonRpcError.invalid_params({"message": f"Unknown mode: {value!r}"})
            session["mode"] = value
        else:
            raise JsonRpcError.invalid_params({"message": f"Unsupported config option: {config_id}"})
        self._save_session(session_id)
        return {"configOptions": self._config_options(session["model"], session["mode"])}

    async def set_model(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if isinstance(params, dict):
            merged = dict(params)
        elif isinstance(params, str) and args:
            merged = {"sessionId": params, "modelId": args[0]}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        if "session_id" in merged and "sessionId" not in merged:
            merged["sessionId"] = merged.pop("session_id")
        session_id, session = self._require_session(merged)
        model_id = (
            merged.get("modelId")
            or merged.get("model_id")
            or merged.get("model")
            or merged.get("value")
            or merged.get("currentModelId")
        )
        if not isinstance(model_id, str) or not model_id:
            raise JsonRpcError.invalid_params({"message": "modelId is required"})
        valid_ids = {m["id"] for m in self._models()}
        if valid_ids and model_id not in valid_ids:
            raise JsonRpcError.invalid_params({"message": f"Unknown VoltaSASS model: {model_id}"})
        session["model"] = model_id
        self._save_session(session_id)
        await self._emit_update(
            session_id,
            {
                "sessionUpdate": "config_option_update",
                "configOptions": self._config_options(session["model"], session["mode"]),
            },
        )
        return {}

    async def set_mode(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if isinstance(params, dict):
            merged = dict(params)
        elif isinstance(params, str) and args:
            merged = {"sessionId": params, "modeId": args[0]}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        if "session_id" in merged and "sessionId" not in merged:
            merged["sessionId"] = merged.pop("session_id")
        session_id, session = self._require_session(merged)
        mode_id = (
            merged.get("modeId")
            or merged.get("mode_id")
            or merged.get("mode")
            or merged.get("value")
            or merged.get("currentModeId")
            or merged.get("id")
        )
        if not isinstance(mode_id, str) or mode_id not in _MODE_IDS:
            raise JsonRpcError.invalid_params({"message": f"Unknown mode: {mode_id!r}"})
        session["mode"] = mode_id
        self._save_session(session_id)
        await self._emit_update(
            session_id,
            {"sessionUpdate": "current_mode_update", "currentModeId": mode_id},
        )
        return {}

    async def cancel(self, params: Any = None, *args: Any, **kwargs: Any) -> None:
        session_id: Any = None
        if isinstance(params, dict):
            session_id = params.get("sessionId") or params.get("session_id")
        elif isinstance(params, str):
            session_id = params
        if not session_id:
            session_id = kwargs.get("session_id") or kwargs.get("sessionId")
        if session_id:
            event = self.cancel_events.get(str(session_id))
            if event is None:
                session = self.sessions.get(str(session_id))
                if session is not None:
                    event = session.get("cancel_event")
            if event is not None:
                event.set()
        return None

    # -- prompt ------------------------------------------------------------------------------

    async def prompt(self, params: Any = None, *args: Any, **kwargs: Any) -> dict[str, Any]:
        # Wire form: {"sessionId":..., "prompt":[...]}
        # Legacy direct form: prompt(session_id, blocks)
        merged: dict[str, Any] = {}
        if isinstance(params, dict):
            merged = dict(params)
        elif isinstance(params, str) and args:
            merged = {"sessionId": params, "prompt": args[0]}
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        if "session_id" in merged and "sessionId" not in merged:
            merged["sessionId"] = merged.pop("session_id")
        session_id, session = self._require_session(merged)
        workspace = Path(session.get("cwd") or str(self.root))
        prompt_blocks = merged.get("prompt")
        if prompt_blocks is None:
            prompt_blocks = merged.get("content") or merged.get("message") or []
        user_text = _extract_prompt_text(prompt_blocks, workspace)
        usage_zero = {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
        if not user_text:
            return {"stopReason": "end_turn", "usage": dict(usage_zero)}

        cancel = asyncio.Event()
        self.cancel_events[session_id] = cancel
        session["cancel_event"] = cancel
        messages: list[dict[str, Any]] = session["messages"]
        messages.append({"role": "user", "content": user_text})
        if session.get("title") in (None, "", "New session"):
            derived = self._derive_title(messages)
            if derived != "New session":
                session["title"] = derived
        self._save_session(session_id)

        model_id = session["model"]
        max_turns = max(1, _env_int("VOLTASASS_MAX_TURNS", 16))
        total_input = 0
        total_output = 0
        total_decode_seconds = 0.0
        stop_reason = "end_turn"
        task_cancelled = False

        try:
            await self._ensure_ready(model_id, cancel)
            if cancel.is_set():
                return {"stopReason": "cancelled", "usage": {"inputTokens": total_input, "outputTokens": total_output, "totalTokens": total_input + total_output}}

            for _turn in range(max_turns):
                if cancel.is_set():
                    stop_reason = "cancelled"
                    break

                streamed: dict[str, Any] = {
                    "thought_called": False,
                    "text_called": False,
                    "any": False,
                    "thought_parts": [],
                    "text_parts": [],
                }

                def _chunk_from(args_: tuple, kwargs_: dict) -> str:
                    if args_ and isinstance(args_[0], str):
                        return args_[0]
                    for key in ("text", "chunk", "content", "delta", "value"):
                        v = kwargs_.get(key)
                        if isinstance(v, str):
                            return v
                    if args_:
                        return _text_from_content(args_[0])
                    return ""

                async def on_thought(*c_args: Any, **c_kwargs: Any) -> None:
                    chunk = _chunk_from(c_args, c_kwargs)
                    if not chunk:
                        return
                    streamed["thought_called"] = True
                    streamed["any"] = True
                    streamed["thought_parts"].append(chunk)
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": chunk},
                        },
                    )

                async def on_text(*c_args: Any, **c_kwargs: Any) -> None:
                    chunk = _chunk_from(c_args, c_kwargs)
                    if not chunk:
                        return
                    streamed["text_called"] = True
                    streamed["any"] = True
                    streamed["text_parts"].append(chunk)
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": chunk},
                        },
                    )

                try:
                    raw_result = await self._stream_chat(
                        model_id=model_id,
                        messages=messages,
                        cancel=cancel,
                        on_thought=on_thought,
                        on_text=on_text,
                        streamed_flag=streamed,
                    )
                except asyncio.CancelledError:
                    if cancel.is_set():
                        stop_reason = "cancelled"
                        break
                    task = asyncio.current_task()
                    if task is not None and hasattr(task, "uncancel"):
                        try:
                            task.uncancel()
                        except Exception:
                            pass
                    raise

                if cancel.is_set():
                    stop_reason = "cancelled"
                    break

                normalized = _normalize_completion(raw_result)
                if normalized.get("cancelled") or cancel.is_set():
                    stop_reason = "cancelled"
                    break
                u_in, u_out, u_total = normalized["usage"]
                total_input += u_in
                total_output += u_out
                total_decode_seconds += float(normalized.get("decode_seconds") or 0.0)
                # u_total ignored; computed at the end.

                raw_content: str = normalized["content"] or ""
                reasoning: str = normalized["reasoning"] or ""
                tool_calls_raw: list[Any] = normalized["tool_calls"] or []

                # Determine effective visible/thought text for storage and
                # for the non-streamed fallback emission.
                streamed_text = "".join(streamed["text_parts"])
                streamed_thought = "".join(streamed["thought_parts"])
                if streamed["text_called"] or streamed["thought_called"]:
                    # Server already emitted via callbacks.
                    if "<think>" in streamed_text:
                        inline_thought, effective_text = _split_thinking(streamed_text)
                        effective_thought = "\n\n".join(
                            t for t in (streamed_thought.strip(), inline_thought) if t
                        )
                    else:
                        effective_text = streamed_text
                        effective_thought = streamed_thought.strip()
                    if reasoning and not effective_thought:
                        effective_thought = reasoning.strip()
                    history_content = raw_content if raw_content else effective_text
                else:
                    if "<think>" in raw_content:
                        thought_inline, effective_text = _split_thinking(raw_content)
                    else:
                        thought_inline, effective_text = "", raw_content
                    effective_thought = "\n\n".join(
                        t for t in (reasoning.strip(), thought_inline) if t
                    )
                    if effective_thought:
                        await self._emit_update(
                            session_id,
                            {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": {"type": "text", "text": effective_thought},
                            },
                        )
                    if effective_text:
                        await self._emit_update(
                            session_id,
                            {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": effective_text},
                            },
                        )
                    history_content = raw_content

                tool_calls = [_normalize_tool_call(tc) for tc in tool_calls_raw]
                if history_content or effective_thought or tool_calls:
                    assistant_entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": history_content if history_content else (None if tool_calls else effective_text),
                    }
                    if effective_thought:
                        assistant_entry["reasoning_content"] = effective_thought
                    if tool_calls:
                        assistant_entry["tool_calls"] = [tc["raw"] for tc in tool_calls]
                    messages.append(assistant_entry)

                if not tool_calls:
                    break

                cancelled_in_tools = False
                for tc in tool_calls:
                    if cancel.is_set():
                        cancelled_in_tools = True
                        break
                    tc_id = tc["id"]
                    tool_name = tc["name"]
                    args_obj: dict[str, Any] = tc["args"]
                    kind = "other"
                    if isinstance(TOOL_KINDS, dict):
                        kind = str(TOOL_KINDS.get(tool_name, "other"))
                    title = self._tool_title(tool_name, args_obj)
                    locations = self._tool_locations(workspace, tool_name, args_obj)

                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": tc_id,
                            "title": title,
                            "kind": kind,
                            "status": "pending",
                            "locations": locations,
                            "rawInput": args_obj,
                        },
                    )

                    mutating = _is_mutating(tool_name)
                    mode = session.get("mode", "code")
                    tool_output: str | None = None
                    failed = False
                    tool_content_blocks: list[dict[str, Any]] | None = None
                    tool_result_locations: list[dict[str, Any]] = []

                    if mode == "ask" and mutating:
                        tool_output = (
                            f"ERROR: Tool '{tool_name}' is disabled in Ask mode. "
                            "Edits and commands are not allowed in Ask mode; use read-only "
                            "tools (list_dir, read_file, search_files) instead."
                        )
                        failed = True
                    elif (
                        mode == "code"
                        and mutating
                        and not _auto_approve_env()
                        and tool_name not in (session.get("approved_always") or set())
                    ):
                        outcome = await self._request_permission(
                            session_id=session_id,
                            tool_call_id=tc_id,
                            title=title,
                            kind=kind,
                            args_obj=args_obj,
                            locations=locations,
                            cancel=cancel,
                        )
                        if cancel.is_set() or outcome == "cancelled":
                            if cancel.is_set():
                                cancelled_in_tools = True
                            tool_output = (
                                f"ERROR: Tool '{tool_name}' was cancelled before execution."
                            )
                            failed = True
                        elif outcome == "allow_once":
                            tool_output = None  # proceed to execute
                        elif outcome == "allow_always":
                            approved = session.get("approved_always")
                            if not isinstance(approved, set):
                                approved = set(approved or [])
                                session["approved_always"] = approved
                            approved.add(tool_name)
                            self._save_session(session_id)
                            tool_output = None
                        elif outcome == "method_not_found":
                            tool_output = (
                                f"ERROR: Tool '{tool_name}' was not executed: this client "
                                "does not support session/request_permission, so mutating "
                                "tools cannot be confirmed. Use Ask/Auto mode or set "
                                "VOLTASASS_AUTO_APPROVE=1 to allow execution."
                            )
                            failed = True
                        else:  # reject_once / reject_always / unknown
                            tool_output = (
                                f"ERROR: Tool '{tool_name}' execution was rejected by the user. "
                                "Do not retry it without user approval."
                            )
                            failed = True

                    if tool_output is None and not cancelled_in_tools:
                        if cancel.is_set():
                            cancelled_in_tools = True
                            tool_output = f"ERROR: Tool '{tool_name}' was cancelled before execution."
                            failed = True
                        else:
                            try:
                                (
                                    tool_output,
                                    failed,
                                    tool_content_blocks,
                                    tool_result_locations,
                                ) = await self._execute_tool(
                                    workspace, tool_name, args_obj, cancel
                                )
                            except asyncio.CancelledError:
                                if cancel.is_set():
                                    cancelled_in_tools = True
                                    tool_output = f"ERROR: Tool '{tool_name}' was cancelled."
                                    failed = True
                                else:
                                    task = asyncio.current_task()
                                    if task is not None and hasattr(task, "uncancel"):
                                        try:
                                            task.uncancel()
                                        except Exception:
                                            pass
                                    raise
                            except Exception as exc:
                                tool_output = f"ERROR: {exc}"
                                failed = True
                    if tool_output is None:
                        tool_output = ""
                        failed = True

                    emit_content = tool_content_blocks if tool_content_blocks else [
                        {
                            "type": "content",
                            "content": {"type": "text", "text": tool_output},
                        }
                    ]
                    emit_locations = tool_result_locations if tool_result_locations else locations
                    await self._emit_update(
                        session_id,
                        {
                            "sessionUpdate": "tool_call_update",
                            "toolCallId": tc_id,
                            "title": title,
                            "kind": kind,
                            "status": "failed" if failed else "completed",
                            "content": emit_content,
                            "locations": emit_locations,
                            "rawOutput": tool_output[:_MAX_RAW_OUTPUT_CHARS],
                        },
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tool_name,
                            "content": tool_output,
                        }
                    )
                    if cancelled_in_tools:
                        break
                if cancelled_in_tools:
                    stop_reason = "cancelled"
                    break
                # loop continues: next model turn sees tool results
            else:
                # max_turns exhausted
                pass
        except asyncio.CancelledError:
            task_cancelled = True
            stop_reason = "cancelled"
            task = asyncio.current_task()
            # If this task cancellation came from shutdown (not the
            # session cancel event), re-raise after cleanup in finally.
            cancelling = 0
            if task is not None and hasattr(task, "cancelling"):
                try:
                    cancelling = task.cancelling()  # type: ignore[attr-defined]
                except Exception:
                    cancelling = 0
            if cancelling:
                # Let finally run, then propagate.  We cannot await here.
                raise
            if task is not None and hasattr(task, "uncancel"):
                try:
                    task.uncancel()
                except Exception:
                    pass
        except Exception as exc:
            _log(f"prompt failed for session {session_id}:\n" + traceback.format_exc())
            stop_reason = "end_turn"
            try:
                await self._emit_update(
                    session_id,
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": f"Error: {exc}"},
                    },
                )
            except Exception:
                pass
        finally:
            self.cancel_events.pop(session_id, None)
            if session.get("cancel_event") is cancel:
                session["cancel_event"] = None
            self._save_session(session_id)

        _ = task_cancelled
        result_payload: dict[str, Any] = {
            "stopReason": stop_reason,
            "usage": {
                "inputTokens": int(total_input),
                "outputTokens": int(total_output),
                "totalTokens": int(total_input + total_output),
            },
        }
        if total_decode_seconds > 0:
            result_payload["_meta"] = {"decodeSeconds": round(total_decode_seconds, 4)}
        return result_payload

    # -- shutdown -----------------------------------------------------------------------------

    async def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        # Signal any in-flight prompt loops first.
        for event in list(self.cancel_events.values()):
            try:
                event.set()
            except Exception:
                pass
        manager = self.server_manager
        if manager is None:
            return
        for attr in ("shutdown", "close", "stop"):
            fn = getattr(manager, attr, None)
            if callable(fn):
                try:
                    await _maybe_await(fn())
                except Exception:
                    _log(f"server_manager.{attr}() failed:\n" + traceback.format_exc())
                return

    close = shutdown


# Module-level constant referenced by _request_permission errno comparison.
METHOD_NOT_FOUND_CODE = -32601

# Alias with the other common capitalisation.
VoltaSASSAcpAgent = VoltaSassAcpAgent


# ---------------------------------------------------------------------------
# Serving entry point
# ---------------------------------------------------------------------------


async def _serve(agent: VoltaSassAcpAgent) -> None:
    loop = asyncio.get_running_loop()
    transport = agent._get_transport()
    if transport is None:
        transport = StdioTransport()
        agent.transport = transport
        agent.conn = transport
    agent.register_handlers(transport)

    stop_event = asyncio.Event()

    def _signal_stop(*_args: Any) -> None:
        try:
            loop.call_soon_threadsafe(stop_event.set)
        except RuntimeError:
            stop_event.set()

    previous_handlers: list[tuple[int, Any]] = []
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            previous = signal.signal(sig, _signal_stop)
            previous_handlers.append((sig, previous))
        except (ValueError, OSError, RuntimeError):
            try:
                loop.add_signal_handler(sig, _signal_stop)
            except (NotImplementedError, RuntimeError, ValueError, OSError):
                pass

    run_coro = transport.run() if callable(getattr(transport, "run", None)) else transport.serve()
    run_task = asyncio.create_task(run_coro)  # type: ignore[arg-type]
    stop_task = asyncio.create_task(stop_event.wait())
    wait_tasks: set[asyncio.Task[Any]] = {run_task, stop_task}
    eof_event = getattr(transport, "eof_event", None)
    eof_task: asyncio.Task[Any] | None = None
    if eof_event is not None:
        try:
            eof_task = asyncio.create_task(eof_event.wait())
            wait_tasks.add(eof_task)
        except Exception:
            eof_task = None

    current = asyncio.current_task()
    try:
        await asyncio.wait(wait_tasks, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        # Outer cancellation (e.g. KeyboardInterrupt via asyncio.run):
        # fall through to cleanup, then re-raise.
        cancelling = 0
        if current is not None and hasattr(current, "cancelling"):
            try:
                cancelling = current.cancelling()  # type: ignore[attr-defined]
            except Exception:
                cancelling = 0
        # Cleanup in the finally below; restore cancellation afterwards.
        try:
            await asyncio.wait_for(asyncio.shield(_cleanup(agent, transport)), timeout=15)
        except Exception:
            pass
        if cancelling and current is not None and hasattr(current, "uncancel"):
            try:
                current.uncancel()
            except Exception:
                pass
        raise
    else:
        await _cleanup(agent, transport)
    finally:
        # Restore previous signal handlers (best effort, main thread only).
        for sig, previous in previous_handlers:
            try:
                signal.signal(sig, previous)
            except (ValueError, OSError, RuntimeError):
                pass
        for task in (run_task, stop_task, eof_task):
            if task is not None and not task.done():
                task.cancel()


async def _cleanup(agent: VoltaSassAcpAgent, transport: Any) -> None:
    current = asyncio.current_task()
    # 1) Tell in-flight prompts to stop.
    for event in list(agent.cancel_events.values()):
        try:
            event.set()
        except Exception:
            pass
    # 2) Cancel transport handler tasks explicitly.
    cancel_handlers = getattr(transport, "cancel_handler_tasks", None)
    if callable(cancel_handlers):
        try:
            cancel_handlers()
        except Exception:
            pass
    # 3) Cancel everything else and gather it (bounded).
    pending = [
        t for t in asyncio.all_tasks() if t is not current and not t.done()
    ]
    for task in pending:
        task.cancel()
    if pending:
        try:
            await asyncio.wait_for(
                asyncio.shield(asyncio.gather(*pending, return_exceptions=True)),
                timeout=10,
            )
        except (asyncio.TimeoutError, TimeoutError):
            _log("timed out waiting for in-flight tasks to cancel")
        except asyncio.CancelledError:
            # Shielded gather was cancelled by a second cancellation;
            # proceed to manager shutdown regardless.
            if current is not None and hasattr(current, "uncancel"):
                try:
                    current.uncancel()
                except Exception:
                    pass
    # 4) ALWAYS shut the managed server down.
    try:
        await agent.shutdown()
    except Exception:
        _log("agent shutdown failed:\n" + traceback.format_exc())


async def amain(agent: VoltaSassAcpAgent | None = None) -> None:
    await _serve(agent if agent is not None else VoltaSassAcpAgent())


def main() -> None:
    """Synchronous entry point: run the ACP agent until EOF/signal."""
    agent = VoltaSassAcpAgent()
    try:
        asyncio.run(_serve(agent))
    except KeyboardInterrupt:
        _log("interrupted; shutting down")
        return


if __name__ == "__main__":  # pragma: no cover
    main()
