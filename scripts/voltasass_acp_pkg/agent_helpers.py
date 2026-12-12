"""Pure helper utilities for VoltaSassAcpAgent (normalization, prompts, dispatch)."""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlparse

from .tools import MUTATING_TOOLS

AGENT_NAME = "voltasass-acp"
AGENT_TITLE = "VoltaSASS"
AGENT_VERSION = "0.2.0"

SYSTEM_PROMPT = (
    "You are VoltaSASS, an autonomous local coding agent operating inside the "
    "user's workspace. Use the provided filesystem and command tools to inspect "
    "files, make minimal accurate edits, and verify your work before answering. "
    "Respond concisely in the user's language."
)

MODES: list[dict[str, str]] = [
    {
        "id": "code",
        "name": "Code",
        "description": "Read, edit files, and run commands with confirmation",
    },
    {
        "id": "auto",
        "name": "Auto",
        "description": "Execute tools automatically without confirmation",
    },
    {
        "id": "ask",
        "name": "Ask",
        "description": "Read-only exploration and Q&A",
    },
]
_MODE_IDS = {m["id"] for m in MODES}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_MAX_RESOURCE_CHARS = 32000
_MAX_RAW_OUTPUT_CHARS = 8000


def _log(message: str) -> None:
    try:
        print(f"[voltasass-acp] {message}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


def _split_thinking(content: str) -> tuple[str, str]:
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        thoughts.append(match.group(1).strip())
        return ""

    visible = _THINK_RE.sub(_collect, content).strip()
    return "\n\n".join(t for t in thoughts if t), visible


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


# ---------------------------------------------------------------------------
# Signature-adaptive calling helpers.
#
# ``.server`` / ``.tools`` are implemented alongside this module; the exact
# parameter *names* are the documented contract, but these helpers tolerate
# common alias spellings (model vs model_id, cancel_event vs cancel, ...)
# and mocks with *args/**kwargs, without ever retrying a call that already
# produced side effects (streamed output / executed a tool).
# ---------------------------------------------------------------------------


def _sig_params(func: Any) -> list[inspect.Parameter] | None:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
    return params


def _semantic_kwargs(
    func: Any,
    canonical: list[tuple[str, list[str], Any]],
) -> tuple[list[Any], dict[str, Any]] | None:
    """Build (args, kwargs) for ``func`` from canonical semantic values.

    ``canonical`` items are (preferred_keyword_name, [aliases...], value).
    Returns None when the signature cannot be satisfied this way (caller
    should fall back to a positional attempt)."""
    params = _sig_params(func)
    if params is None:
        return None
    named = [
        p
        for p in params
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if not named:
        # *args/**kwargs-only callable (typically a mock): let the caller
        # choose a positional form.
        return None
    if any(p.kind == inspect.Parameter.POSITIONAL_ONLY for p in named):
        return None

    by_name: dict[str, inspect.Parameter] = {p.name: p for p in named}
    kwargs: dict[str, Any] = {}
    assigned: set[str] = set()
    for preferred, aliases, value in canonical:
        chosen = next((a for a in aliases if a in by_name), None)
        if chosen is not None:
            kwargs[chosen] = value
            assigned.add(preferred)
        elif has_var_kw:
            kwargs[preferred] = value
            assigned.add(preferred)
    # Unsatisfied required parameters?
    for p in named:
        if p.default is inspect.Parameter.empty and p.name not in kwargs:
            # Maybe an alias of a canonical value was assigned under a
            # different name -- handled above -- otherwise unsatisfiable.
            return None
    _ = (has_var_pos, assigned)
    return ([], kwargs)


async def _invoke(func: Any, canonical: list[tuple[str, list[str], Any]], positional: list[Any]) -> Any:
    built = _semantic_kwargs(func, canonical)
    if built is not None:
        args, kwargs = built
        return await _maybe_await(func(*args, **kwargs))
    return await _maybe_await(func(*positional))


def _is_mutating(tool_name: str) -> bool:
    try:
        return tool_name in MUTATING_TOOLS
    except Exception:
        return False


def _auto_approve_env() -> bool:
    return os.environ.get("VOLTASASS_AUTO_APPROVE") == "1"


# ---------------------------------------------------------------------------
# Prompt content extraction
# ---------------------------------------------------------------------------


def _resolve_link_path(workspace: Path, uri_or_path: str) -> Path | None:
    """Resolve a resource_link uri/path inside ``workspace`` or return None."""
    raw = (uri_or_path or "").strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    if parsed.scheme in ("file", "vscode", "untitled"):
        if parsed.scheme != "file":
            return None
        path_str = unquote(parsed.path or "")
        # file:///D:/x -> /D:/x on Windows
        if re.match(r"^/[A-Za-z]:", path_str):
            path_str = path_str[1:]
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            path_str = f"\\\\{parsed.netloc}{path_str}"
        candidate = Path(path_str)
    elif parsed.scheme and len(parsed.scheme) > 1:
        # http:, https:, etc. -- not a local file.
        return None
    else:
        candidate = Path(unquote(raw))
    root = workspace.resolve()
    combined = candidate if candidate.is_absolute() else (root / candidate)
    try:
        resolved = combined.resolve()
        resolved.relative_to(root)
    except (ValueError, OSError):
        return None
    return resolved


def _extract_prompt_text(prompt: Any, workspace: Path) -> str:
    parts: list[str] = []
    if isinstance(prompt, str):
        return prompt.strip()
    if not isinstance(prompt, Iterable):
        return ""
    for block in prompt:
        if isinstance(block, str):
            if block:
                parts.append(block)
            continue
        if not isinstance(block, dict):
            # Object-style content block (defensive; wire format is dicts).
            text = getattr(block, "text", None)
            if isinstance(text, str) and text:
                parts.append(text)
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif btype == "resource":
            resource = block.get("resource")
            text = None
            if isinstance(resource, dict):
                text = resource.get("text") or resource.get("contents")
            if not isinstance(text, str) or not text:
                text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
        elif btype == "resource_link":
            uri = block.get("uri") or block.get("path") or block.get("url") or ""
            name = block.get("name") or ""
            target = _resolve_link_path(workspace, str(uri)) if uri else None
            if target is not None and target.is_file():
                try:
                    content = target.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    content = ""
                if content:
                    if len(content) > _MAX_RESOURCE_CHARS:
                        content = content[:_MAX_RESOURCE_CHARS] + "\n...(truncated)"
                    parts.append(content)
                    continue
            # Outside workspace / missing / non-file: expose only the
            # link identity, never file contents.
            label = name or str(uri)
            if label:
                parts.append(f"[linked resource: {label}]")
        else:
            # Unknown block type with a text payload: include the text.
            text = block.get("text")
            if isinstance(text, str) and text:
                parts.append(text)
            elif isinstance(block.get("resource"), dict):
                rtext = block["resource"].get("text")
                if isinstance(rtext, str) and rtext:
                    parts.append(rtext)
    return "\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Normalisation of model / tool results (defensive about shapes)
# ---------------------------------------------------------------------------


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                inner = item.get("content")
                if isinstance(inner, dict) and isinstance(inner.get("text"), str):
                    parts.append(inner["text"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _usage_tuple(source: Any) -> tuple[int, int, int]:
    def _get(obj: Any, *names: str) -> int:
        if isinstance(obj, dict):
            for n in names:
                v = obj.get(n)
                if isinstance(v, (int, float)):
                    return int(v)
        else:
            for n in names:
                v = getattr(obj, n, None)
                if isinstance(v, (int, float)):
                    return int(v)
        return 0

    if source is None:
        return (0, 0, 0)
    inp = _get(source, "input_tokens", "inputTokens", "prompt_tokens", "promptTokens", "input")
    out = _get(source, "output_tokens", "outputTokens", "completion_tokens", "completionTokens", "output")
    total = _get(source, "total_tokens", "totalTokens", "total")
    if not total:
        total = inp + out
    return (inp, out, total)


def _normalize_completion(result: Any) -> dict[str, Any]:
    """Return {content, reasoning, tool_calls(raw list), usage tuple, cancelled}."""
    empty: dict[str, Any] = {"content": "", "reasoning": "", "tool_calls": [], "usage": (0, 0, 0), "cancelled": False, "decode_seconds": 0.0}
    if result is None:
        return empty
    if isinstance(result, str):
        return {**empty, "content": result}
    if isinstance(result, (list, tuple)):
        if result and all(isinstance(x, dict) for x in result) and any(
            "function" in x or "tool_calls" in x or "name" in x for x in result
        ):
            return {**empty, "tool_calls": list(result)}
        content = _text_from_content(result[0]) if result else ""
        tool_calls: list[Any] = []
        usage = (0, 0, 0)
        for extra in result[1:]:
            if isinstance(extra, list) and extra and isinstance(extra[0], (dict, object)):
                if not tool_calls:
                    tool_calls = list(extra)
            elif isinstance(extra, dict):
                usage = _usage_tuple(extra.get("usage", extra))
        return {"content": content, "reasoning": "", "tool_calls": tool_calls, "usage": usage, "cancelled": False}
    if isinstance(result, dict):
        usage = _usage_tuple(result.get("usage", result))
        choices = result.get("choices")
        msg: dict[str, Any] = {}
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            first = choices[0]
            if isinstance(first.get("message"), dict):
                msg = first["message"]
            elif isinstance(first.get("delta"), dict):
                msg = first["delta"]
            else:
                msg = first
            if not usage[2] and isinstance(first.get("usage"), dict):
                usage = _usage_tuple(first["usage"])
        elif isinstance(result.get("message"), dict):
            msg = result["message"]
        else:
            msg = result
        content = ""
        for key in ("content", "text", "response", "output_text", "output"):
            if key in msg:
                content = _text_from_content(msg.get(key))
                break
        reasoning = ""
        for key in ("reasoning_content", "reasoning", "thought", "thinking", "thoughts"):
            v = msg.get(key)
            if isinstance(v, str) and v:
                reasoning = v
                break
        tool_calls = msg.get("tool_calls") or msg.get("toolCalls") or []
        if not isinstance(tool_calls, list):
            tool_calls = []
        cancelled = bool(result.get("cancelled") or msg.get("cancelled"))
        return {"content": content, "reasoning": reasoning, "tool_calls": tool_calls, "usage": usage, "cancelled": cancelled, "decode_seconds": float(result.get("decode_seconds") or 0.0)}
    # Object with attributes (type-checked, so mocks auto-attrs don't leak).
    content = _text_from_content(getattr(result, "content", None))
    reasoning_attr = getattr(result, "reasoning_content", None) or getattr(result, "reasoning", None)
    reasoning = reasoning_attr if isinstance(reasoning_attr, str) else ""
    tcs = getattr(result, "tool_calls", None)
    if not isinstance(tcs, list):
        tcs = getattr(result, "toolCalls", None)
    if not isinstance(tcs, list):
        tcs = []
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tcs,
        "usage": _usage_tuple(getattr(result, "usage", None)),
        "cancelled": bool(getattr(result, "cancelled", False) is True),
    }


def _normalize_tool_call(tc: Any) -> dict[str, Any]:
    """Return {id, name, args(dict), raw(OpenAI-shaped dict)}."""
    tc_id = ""
    name = ""
    raw_args: Any = None
    if isinstance(tc, dict):
        tc_id = str(tc.get("id") or tc.get("toolCallId") or tc.get("tool_call_id") or "")
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else None
        if fn is not None:
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
        if not name:
            name = str(tc.get("name") or tc.get("tool") or tc.get("toolName") or "")
        if raw_args is None:
            for key in ("arguments", "args", "input", "parameters", "params"):
                if key in tc:
                    raw_args = tc.get(key)
                    break
    else:
        tc_id = str(getattr(tc, "id", None) or "")
        fn = getattr(tc, "function", None)
        if fn is not None:
            name = str(getattr(fn, "name", "") or "")
            raw_args = getattr(fn, "arguments", None)
        if not name:
            name = str(getattr(tc, "name", "") or "")
        if raw_args is None:
            raw_args = getattr(tc, "arguments", None)
    if isinstance(raw_args, str):
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
        except (json.JSONDecodeError, ValueError):
            args_obj = {}
    elif isinstance(raw_args, dict):
        args_obj = raw_args
    else:
        args_obj = {}
    if not isinstance(args_obj, dict):
        args_obj = {"value": args_obj}
    if not tc_id:
        tc_id = f"call_{uuid.uuid4().hex[:12]}"
    raw = {
        "id": tc_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args_obj, ensure_ascii=False),
        },
    }
    return {"id": tc_id, "name": name, "args": args_obj, "raw": raw}


def _normalize_tool_result(result: Any) -> tuple[str, bool, list[dict[str, Any]] | None, Any]:
    """Return (output_text, failed, content_blocks_or_None, raw_locations).

    The ``.tools`` contract returns
    ``{"ok": bool, "output": str, "content": [...], "locations": [...]}``;
    plain-string and (text, is_error) tuple returns are also tolerated.
    ``output`` (not ``content``) is the model-visible text: for
    write/edit tools ``content`` carries ACP diff blocks instead.
    """
    if isinstance(result, str):
        return result, result.startswith("ERROR:"), None, None
    if isinstance(result, tuple) and len(result) >= 2:
        text, flag = result[0], result[1]
        text_str = text if isinstance(text, str) else _text_from_content(text) or str(text)
        failed = bool(flag) if isinstance(flag, bool) else text_str.startswith("ERROR:")
        return text_str, failed or text_str.startswith("ERROR:"), None, None
    if isinstance(result, dict):
        text_str: str | None = None
        for key in ("output", "text", "result", "rawOutput"):
            if key in result:
                text_val = result.get(key)
                if isinstance(text_val, list):
                    text_str = _text_from_content(text_val)
                elif text_val is not None:
                    text_str = text_val if isinstance(text_val, str) else str(text_val)
                break
        if text_str is None and "content" in result:
            text_str = _text_from_content(result.get("content"))
        if text_str is None:
            text_str = json.dumps(result, ensure_ascii=False)
        ok_val = result.get("ok")
        if isinstance(ok_val, bool):
            failed = not ok_val
        else:
            failed = bool(
                result.get("isError")
                or result.get("is_error")
                or result.get("error")
                or result.get("status") in ("failed", "error")
            )
        failed = failed or text_str.startswith("ERROR:")
        content_blocks: list[dict[str, Any]] | None = None
        raw_content = result.get("content")
        if isinstance(raw_content, list) and raw_content and all(
            isinstance(item, dict) and "type" in item for item in raw_content
        ):
            content_blocks = list(raw_content)
        return text_str, failed, content_blocks, result.get("locations")
    if result is None:
        return "", True, None, None
    text_str = _text_from_content(result) or str(result)
    return text_str, text_str.startswith("ERROR:"), None, None


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _text_from_content(content).strip()
    return ""


