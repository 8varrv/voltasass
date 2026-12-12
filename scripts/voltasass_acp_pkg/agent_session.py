"""Session persistence, model/config metadata, and tool-execution mixin."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import traceback
import uuid
from pathlib import Path
from typing import Any, Iterable

from .agent_helpers import (
    MODES,
    SYSTEM_PROMPT,
    _MODE_IDS,
    _invoke,
    _log,
    _maybe_await,
    _message_text,
    _normalize_tool_result,
    _now_iso,
    _semantic_kwargs,
    _sig_params,
)
from .protocol import JsonRpcError
from .server import (
    discover_models,
    preferred_default_model,
)
from .tools import (
    execute_tool,
    tool_locations,
    tool_title,
)


class _AgentSessionMixin:
    """Mixin providing model/mode payloads, session persistence, and tool helpers."""


    # -- models -------------------------------------------------------------------

    def _discover_models(self) -> list[dict[str, Any]]:
        root, base_url = self.root, self.base_url
        result: Any = None
        built = _semantic_kwargs(
            discover_models,
            [
                ("root", ["root", "root_path", "workspace", "workspace_root", "base_path"], root),
                ("base_url", ["base_url", "url", "server_url", "endpoint"], base_url),
            ],
        )
        attempts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        if built is not None:
            attempts.append(built)
        else:
            params = _sig_params(discover_models)
            if params is not None and len(params) == 0:
                attempts.append(((), {}))
            elif params is not None and len(params) == 1 and not (
                params[0].kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ):
                if "url" in params[0].name:
                    attempts.append(((base_url,), {}))
                else:
                    attempts.append(((root,), {}))
        attempts += [((root, base_url), {}), ((root,), {}), ((base_url,), {}), ((), {})]
        seen: set[tuple[str, tuple[str, ...]]] = set()
        last_exc: Exception | None = None
        for args, kwargs in attempts:
            key = (repr(args), tuple(sorted(kwargs)))
            # NOTE: Path reprs differ per attempt; dedupe only exact repeats.
            if key in seen:
                continue
            seen.add(key)
            try:
                result = discover_models(*args, **kwargs)
                break
            except TypeError as exc:
                last_exc = exc
                continue
        if result is None and last_exc is not None:
            _log(f"discover_models failed: {last_exc}")
            result = []
        normalized: list[dict[str, Any]] = []
        if isinstance(result, Iterable) and not isinstance(result, (str, dict)):
            for entry in result:
                if isinstance(entry, str):
                    normalized.append({"id": entry, "name": entry, "description": ""})
                elif isinstance(entry, dict):
                    model_id = entry.get("id") or entry.get("modelId") or entry.get("model_id") or entry.get("name")
                    if not model_id:
                        continue
                    item = dict(entry)
                    item["id"] = str(model_id)
                    item["name"] = str(entry.get("name") or model_id)
                    item["description"] = entry.get("description") or ""
                    normalized.append(item)
                else:
                    model_id = getattr(entry, "id", None) or getattr(entry, "modelId", None)
                    if model_id:
                        normalized.append(
                            {
                                "id": str(model_id),
                                "name": str(getattr(entry, "name", None) or model_id),
                                "description": str(getattr(entry, "description", "") or ""),
                            }
                        )
        if not normalized:
            fallback = os.environ.get("VOLTASASS_MODEL", "Qwen4-35B-A3B-IQ4_XS").strip() or "Qwen4-35B-A3B-IQ4_XS"
            normalized = [{"id": fallback, "name": fallback, "description": "Default VoltaSASS model", "kind": "default"}]
        self._models_cache = normalized
        return normalized

    def _models(self, *, refresh: bool = True) -> list[dict[str, Any]]:
        if not refresh and self._models_cache is not None:
            return self._models_cache
        return self._discover_models()

    def _preferred_model(self, models: list[dict[str, Any]]) -> str:
        if not models:
            return os.environ.get("VOLTASASS_MODEL", "Qwen4-35B-A3B-IQ4_XS")
        try:
            result = preferred_default_model(models)  # type: ignore[arg-type]
            if isinstance(result, str) and result:
                return result
        except TypeError:
            pass
        except Exception:
            _log("preferred_default_model failed:\n" + traceback.format_exc())
        try:
            result = preferred_default_model(models, self.root, self.base_url)  # type: ignore[call-arg]
            if isinstance(result, str) and result:
                return result
        except Exception:
            pass
        override = os.environ.get("VOLTASASS_MODEL", "").strip()
        if override and any(m["id"] == override for m in models):
            return override
        for entry in models:
            if entry.get("kind") == "live":
                return entry["id"]
        return models[0]["id"]

    # -- ACP payload builders -------------------------------------------------------

    def _available_models(self) -> list[dict[str, Any]]:
        return [
            {
                "modelId": m["id"],
                "name": m.get("name") or m["id"],
                "description": m.get("description") or "",
            }
            for m in self._models()
        ]

    def _models_payload(self, current_model: str) -> dict[str, Any]:
        return {"currentModelId": current_model, "availableModels": self._available_models()}

    def _modes_payload(self, current_mode: str) -> dict[str, Any]:
        if current_mode not in _MODE_IDS:
            current_mode = "code"
        return {"currentModeId": current_mode, "availableModes": [dict(m) for m in MODES]}

    def _config_options(self, current_model: str, current_mode: str = "code") -> list[dict[str, Any]]:
        if current_mode not in _MODE_IDS:
            current_mode = "code"
        model_options = [
            {
                "value": m["id"],
                "name": m.get("name") or m["id"],
                "description": m.get("description") or "",
            }
            for m in self._models()
        ]
        return [
            {
                "id": "model",
                "name": "Model",
                "description": "Local VoltaSASS model",
                "category": "model",
                "type": "select",
                "currentValue": current_model,
                "options": model_options,
            },
            {
                "id": "mode",
                "name": "Mode",
                "description": "Agent interaction mode",
                "category": "mode",
                "type": "select",
                "currentValue": current_mode,
                "options": [
                    {"value": m["id"], "name": m["name"], "description": m["description"]}
                    for m in MODES
                ],
            },
        ]

    # -- session persistence -----------------------------------------------------------

    def _session_path(self, session_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(session_id))
        if safe in ("", ".", ".."):
            safe = "session"
        return self.state_dir / f"{safe}.json"

    def _derive_title(self, messages: list[dict[str, Any]]) -> str:
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                text = _message_text(msg.get("content")).strip().splitlines()
                if text and text[0].strip():
                    title = text[0].strip()
                    return title[:80] + ("…" if len(title) > 80 else "")
        return "New session"

    def _runtime_from_saved(self, saved: dict[str, Any], session_id: str | None = None, cwd: str | None = None) -> dict[str, Any]:
        sid = str(
            session_id
            or saved.get("sessionId")
            or saved.get("session_id")
            or saved.get("id")
            or f"vsass_{uuid.uuid4().hex[:16]}"
        )
        messages_raw = saved.get("messages")
        messages: list[dict[str, Any]] = []
        if isinstance(messages_raw, list):
            for msg in messages_raw:
                if isinstance(msg, dict) and "role" in msg:
                    messages.append(dict(msg))
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
                m for m in messages if m.get("role") != "system"
            ]
        model = (
            saved.get("model")
            or saved.get("modelId")
            or saved.get("currentModelId")
            or saved.get("model_id")
        )
        if not isinstance(model, str) or not model:
            model = self._preferred_model(self._models())
        mode = saved.get("mode") or saved.get("currentModeId") or saved.get("current_mode") or "code"
        if mode not in _MODE_IDS:
            mode = "code"
        approved_raw = (
            saved.get("approvedAlways")
            or saved.get("alwaysApprovedTools")
            or saved.get("approved_always")
            or saved.get("approvedTools")
            or []
        )
        approved: set[str] = set()
        if isinstance(approved_raw, Iterable) and not isinstance(approved_raw, str):
            approved = {str(x) for x in approved_raw}
        title = saved.get("title")
        if not isinstance(title, str) or not title or title == "New session":
            derived = self._derive_title(messages)
            title = derived if derived != "New session" else (title if isinstance(title, str) and title else "New session")
        return {
            "session_id": sid,
            "cwd": str(cwd or saved.get("cwd") or str(self.root)),
            "model": str(model),
            "mode": str(mode),
            "messages": messages,
            "title": title,
            "created_at": saved.get("createdAt") or saved.get("created_at") or _now_iso(),
            "updated_at": saved.get("updatedAt") or saved.get("updated_at") or _now_iso(),
            "mcp_servers": saved.get("mcpServers") or saved.get("mcp_servers") or [],
            "approved_always": approved,
            "cancel_event": None,
        }

    def _new_runtime_session(self, session_id: str, cwd: str, model: str, mode: str = "code", mcp_servers: Any = None) -> dict[str, Any]:
        now = _now_iso()
        return {
            "session_id": session_id,
            "cwd": str(cwd or str(self.root)),
            "model": model,
            "mode": mode if mode in _MODE_IDS else "code",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}],
            "title": "New session",
            "created_at": now,
            "updated_at": now,
            "mcp_servers": list(mcp_servers) if isinstance(mcp_servers, list) else [],
            "approved_always": set(),
            "cancel_event": None,
        }

    def _persistable(self, session: dict[str, Any]) -> dict[str, Any]:
        return {
            "session_id": session["session_id"],
            "sessionId": session["session_id"],
            "cwd": session.get("cwd", ""),
            "model": session.get("model", ""),
            "modelId": session.get("model", ""),
            "mode": session.get("mode", "code"),
            "currentModeId": session.get("mode", "code"),
            "title": session.get("title", "New session"),
            "createdAt": session.get("created_at", _now_iso()),
            "updatedAt": session.get("updated_at", _now_iso()),
            "messages": session.get("messages", []),
            "mcpServers": session.get("mcp_servers", []),
            "approvedAlways": sorted(session.get("approved_always") or set()),
        }

    def _save_session(self, session_id: str) -> None:
        session = self.sessions.get(session_id)
        if session is None:
            return
        session["updated_at"] = _now_iso()
        # Keep title in sync once a user message exists.
        if session.get("title") in (None, "", "New session"):
            derived = self._derive_title(session.get("messages", []))
            if derived != "New session":
                session["title"] = derived
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            path = self._session_path(session_id)
            payload = json.dumps(self._persistable(session), ensure_ascii=False, indent=2)
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        except OSError as exc:
            _log(f"failed to save session {session_id}: {exc}")
        except (TypeError, ValueError) as exc:
            _log(f"failed to serialize session {session_id}: {exc}")

    def _load_saved_session(self, session_id: str) -> dict[str, Any] | None:
        path = self._session_path(session_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _require_session(self, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        session_id = params.get("sessionId") or params.get("session_id") or params.get("sessionID")
        if not session_id or not isinstance(session_id, str):
            raise JsonRpcError.invalid_params({"message": "sessionId is required"})
        session = self.sessions.get(session_id)
        if session is None:
            raise JsonRpcError.invalid_params({"message": f"Unknown session: {session_id}"})
        return session_id, session

    # -- tool helpers --------------------------------------------------------------

    def _tool_title(self, tool_name: str, args_obj: dict[str, Any]) -> str:
        result: Any = None
        built = _semantic_kwargs(
            tool_title,
            [
                ("tool_name", ["tool_name", "name", "tool"], tool_name),
                ("args", ["args", "arguments", "args_obj", "input", "parameters"], args_obj),
            ],
        )
        if built is not None:
            args, kwargs = built
            try:
                result = tool_title(*args, **kwargs)
            except Exception:
                result = None
        else:
            params = _sig_params(tool_title)
            if params is not None and len(params) == 0:
                result = None
            elif params is not None and len(params) == 1 and params[0].kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                try:
                    result = tool_title(tool_name)  # type: ignore[arg-type]
                except Exception:
                    result = None
            else:
                try:
                    result = tool_title(tool_name, args_obj)  # type: ignore[operator]
                except Exception:
                    result = None
        if isinstance(result, str) and result:
            return result
        compact = json.dumps(args_obj, ensure_ascii=False)
        if len(compact) > 120:
            compact = compact[:120] + "…"
        return f"{tool_name}({compact})" if compact != "{}" else tool_name

    def _normalize_locations(self, raw: Any, tool_name: str, args_obj: dict[str, Any]) -> list[dict[str, Any]]:
        locations: list[dict[str, Any]] = []
        items: list[Any] = []
        if isinstance(raw, list):
            items = list(raw)
        elif isinstance(raw, dict):
            items = [raw]
        elif isinstance(raw, str) and raw:
            items = [raw]
        for item in items:
            if isinstance(item, dict):
                loc: dict[str, Any] = {}
                path_val = item.get("path") or item.get("uri") or item.get("file")
                if path_val is not None:
                    loc["path"] = str(path_val)
                if isinstance(item.get("line"), int):
                    loc["line"] = item["line"]
                elif isinstance(item.get("line"), float):
                    loc["line"] = int(item["line"])
                # Preserve any other standard-ish keys untouched.
                for key in ("column", "endLine", "endColumn"):
                    if key in item:
                        loc[key] = item[key]
                if loc:
                    locations.append(loc)
            elif isinstance(item, str):
                locations.append({"path": item})
            else:
                p = getattr(item, "path", None)
                if isinstance(p, str) and p:
                    loc = {"path": p}
                    line = getattr(item, "line", None)
                    if isinstance(line, int):
                        loc["line"] = line
                    locations.append(loc)
        if locations:
            return locations
        # Fallback: derive from the tool arguments.
        for key in ("path", "file", "filename", "filepath"):
            v = args_obj.get(key)
            if isinstance(v, str) and v:
                loc = {"path": v}
                start = args_obj.get("start_line") or args_obj.get("line")
                if isinstance(start, int):
                    loc["line"] = start
                return [loc]
        return []

    def _tool_locations(self, workspace: Path, tool_name: str, args_obj: dict[str, Any]) -> list[dict[str, Any]]:
        raw: Any = None
        built = _semantic_kwargs(
            tool_locations,
            [
                ("workspace", ["workspace", "root", "cwd", "workspace_root", "root_path"], workspace),
                ("tool_name", ["tool_name", "name", "tool"], tool_name),
                ("args", ["args", "arguments", "args_obj", "input", "parameters"], args_obj),
            ],
        )
        if built is not None:
            args, kwargs = built
            try:
                raw = tool_locations(*args, **kwargs)
            except Exception:
                raw = None
        else:
            for attempt in ((workspace, tool_name, args_obj), (tool_name, args_obj), (args_obj,), (workspace, args_obj)):
                try:
                    raw = tool_locations(*attempt)  # type: ignore[operator]
                    break
                except Exception:
                    raw = None
                    continue
        return self._normalize_locations(raw, tool_name, args_obj)

    async def _execute_tool(
        self, workspace: Path, tool_name: str, args_obj: dict[str, Any], cancel: asyncio.Event
    ) -> tuple[str, bool, list[dict[str, Any]] | None, list[dict[str, Any]]]:
        canonical = [
            ("workspace", ["workspace", "root", "cwd", "workspace_root", "root_path"], workspace),
            ("tool_name", ["tool_name", "name", "tool"], tool_name),
            ("args", ["args", "arguments", "args_obj", "input", "parameters"], args_obj),
            ("cancel", ["cancel", "cancel_event", "cancelEvent", "stop_event"], cancel),
        ]
        params = _sig_params(execute_tool)
        named = [
            p
            for p in (params or [])
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if params is not None and not named:
            # *args/**kwargs (mock): spec form is positional.
            result = await _maybe_await(execute_tool(workspace, tool_name, args_obj, cancel))
        elif params is not None and len(named) >= 4 and not any(p.kind == inspect.Parameter.POSITIONAL_ONLY for p in named):
            result = await _invoke(execute_tool, canonical, [workspace, tool_name, args_obj, cancel])
        elif params is not None and 1 <= len(named) < 4:
            # Fewer params than the spec form: map by name, positional fallback.
            result = await _invoke(execute_tool, canonical, [workspace, tool_name, args_obj, cancel][: len(named)])
        else:
            result = await _maybe_await(execute_tool(workspace, tool_name, args_obj, cancel))
        text, failed, content_blocks, raw_locations = _normalize_tool_result(result)
        result_locations: list[dict[str, Any]] = []
        if isinstance(raw_locations, list) and raw_locations:
            result_locations = self._normalize_locations(raw_locations, tool_name, args_obj)
        return text, failed, content_blocks, result_locations
