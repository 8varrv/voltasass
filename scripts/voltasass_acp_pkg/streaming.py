"""HTTP/SSE streaming client, <think> splitter, and network/process helpers."""

from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import os
import socket
import subprocess
import threading
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

from .model_discovery import DEFAULT_URL


def _parse_url(base_url: str) -> tuple[str, str, int]:
    parsed = urlsplit(str(base_url) if base_url else "")
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, host, int(port)


def _parse_host_port(base_url: str) -> tuple[str, int]:
    _scheme, host, port = _parse_url(base_url)
    return host, port


parse_host_port = _parse_host_port


def _format_host(host: str) -> str:
    host = str(host)
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _port_is_free(host: str, port: int) -> bool:
    sock: socket.socket | None = None
    try:
        family = socket.AF_INET6 if ":" in str(host) else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.bind((host, int(port)))
        return True
    except Exception:
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _find_free_port(host: str, port: int) -> int:
    """Return *port* if free, otherwise an ephemeral free port on *host*."""

    if _port_is_free(host, port):
        return int(port)
    sock: socket.socket | None = None
    try:
        bind_host = host
        family = socket.AF_INET6 if ":" in str(bind_host) else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.bind((bind_host, 0))
        assigned = sock.getsockname()
        chosen = int(assigned[1])  # type: ignore[index]
        return chosen
    except Exception as exc:
        raise RuntimeError(
            f"Could not find a free port on {host} (requested {port}): {exc}"
        ) from exc
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass


def _proc_has_exited(proc: Any) -> bool:
    if proc is None:
        return True
    try:
        result = proc.poll()
    except Exception:
        return True
    # Real Popen.poll() returns None while running and an int exit code
    # afterwards.  Treat only an int as "exited" so loose fakes/mocks
    # whose poll() returns a non-int sentinel count as still running.
    return isinstance(result, int)


def _proc_is_running(proc: Any) -> bool:
    return proc is not None and not _proc_has_exited(proc)


def _close_connection(conn: Any) -> None:
    if conn is None:
        return
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
    try:
        conn.close()
    except Exception:
        pass


def _partial_suffix_len(text: str, tag: str) -> int:
    max_hold = min(len(text), len(tag) - 1)
    for n in range(max_hold, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class _ThinkSplitter:
    """Incrementally split streamed content on ``<think>...</think>``.

    A suffix that could be the start of a tag split across chunks is
    held back until the next chunk (or :meth:`flush`) disambiguates it.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self.in_think: bool = False
        self.pending: str = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        buf = self.pending + text
        self.pending = ""
        while buf:
            if not self.in_think:
                idx = buf.find(self._OPEN)
                if idx >= 0:
                    if idx:
                        out.append(("text", buf[:idx]))
                    self.in_think = True
                    buf = buf[idx + len(self._OPEN):]
                    continue
                hold = _partial_suffix_len(buf, self._OPEN)
                emit = buf[: len(buf) - hold] if hold else buf
                if emit:
                    out.append(("text", emit))
                self.pending = buf[len(buf) - hold:] if hold else ""
                break
            else:
                idx = buf.find(self._CLOSE)
                if idx >= 0:
                    if idx:
                        out.append(("thought", buf[:idx]))
                    self.in_think = False
                    buf = buf[idx + len(self._CLOSE):]
                    continue
                hold = _partial_suffix_len(buf, self._CLOSE)
                emit = buf[: len(buf) - hold] if hold else buf
                if emit:
                    out.append(("thought", emit))
                self.pending = buf[len(buf) - hold:] if hold else ""
                break
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.pending:
            return []
        kind = "thought" if self.in_think else "text"
        value = self.pending
        self.pending = ""
        return [(kind, value)]

    def discard(self) -> None:
        self.pending = ""


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
            elif part is not None:
                parts.append(str(part))
        return "".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return str(content["text"])
        if isinstance(content.get("content"), str):
            return str(content["content"])
        return ""
    return str(content)


def _merge_usage(target: dict[str, int], usage: Any) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if value is None:
            continue
        try:
            target[key] = int(value)
        except Exception:
            continue
    if target.get("total_tokens", 0) == 0 and (
        target.get("prompt_tokens", 0) or target.get("completion_tokens", 0)
    ):
        target["total_tokens"] = target.get("prompt_tokens", 0) + target.get(
            "completion_tokens", 0
        )


def _merge_tool_call_delta(
    by_index: dict[int, dict[str, Any]], tc_delta: Any, fallback_index: int
) -> None:
    if not isinstance(tc_delta, dict):
        return
    raw_index = tc_delta.get("index", fallback_index)
    try:
        idx = int(raw_index)  # type: ignore[arg-type]
    except Exception:
        idx = fallback_index
    entry = by_index.setdefault(
        idx,
        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
    )
    if tc_delta.get("id"):
        entry["id"] = str(tc_delta["id"])
    if tc_delta.get("type"):
        entry["type"] = str(tc_delta["type"])
    fn = tc_delta.get("function")
    if not isinstance(fn, dict):
        fn = {}
    name_val = fn.get("name") if "name" in fn else tc_delta.get("name")
    if name_val:
        name_str = str(name_val)
        current = entry["function"].get("name", "")
        if not current:
            entry["function"]["name"] = name_str
        elif name_str != current:
            entry["function"]["name"] = current + name_str
    args_val = fn.get("arguments") if "arguments" in fn else tc_delta.get("arguments")
    if args_val is None:
        return
    if isinstance(args_val, (dict, list)):
        entry["function"]["arguments"] = json.dumps(args_val, ensure_ascii=False)
    else:
        entry["function"]["arguments"] = entry["function"].get("arguments", "") + str(
            args_val
        )


def _chat_completion_worker(
    loop: asyncio.AbstractEventLoop,
    queue: "asyncio.Queue[tuple[str, Any]]",
    holder: dict[str, Any],
    payload_bytes: bytes,
    scheme: str,
    host: str,
    port: int,
    path: str,
) -> None:
    """Worker thread: blocking http.client POST, lines pushed to *queue*."""

    def push(item: tuple[str, Any]) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except Exception:
            pass

    conn: http.client.HTTPConnection | None = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=300)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=300)
        holder["conn"] = conn
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "text/event-stream, application/json",
            "Connection": "close",
        }
        api_key = os.environ.get("VOLTASASS_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("POST", path, body=payload_bytes, headers=headers)
        resp = conn.getresponse()
        holder["response"] = resp
        push(("headers", (int(getattr(resp, "status", 0) or 0), resp.getheader("Content-Type") or "")))
        while True:
            line = resp.readline()
            if not line:
                break
            push(("line", line))
    except Exception as exc:  # noqa: BLE001 - surfaced to the async consumer
        push(("error", exc))
    finally:
        push(("done", None))
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


async def stream_chat_completion(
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
    """Stream a chat completion from a VoltaSASS/OpenAI-compatible server.

    Sends ``POST <base_url>/v1/chat/completions`` with ``"stream": True``
    via ``http.client`` in a worker thread feeding an ``asyncio.Queue``,
    so setting *cancel* closes the underlying connection immediately.
    Both SSE streaming and a plain ``application/json`` response are
    handled transparently.
    """

    usage: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    def _empty(cancelled: bool) -> dict[str, Any]:
        return {
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "usage": dict(usage),
            "cancelled": cancelled,
        }

    if cancel is not None and cancel.is_set():
        return _empty(True)

    base = str(base_url or DEFAULT_URL).rstrip("/")
    scheme, host, port = _parse_url(base)
    parsed = urlsplit(base)
    prefix = (parsed.path or "").rstrip("/")
    if prefix.endswith("/v1/chat/completions"):
        path = prefix
    else:
        path = f"{prefix}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    holder: dict[str, Any] = {}
    thread = threading.Thread(
        target=_chat_completion_worker,
        args=(loop, queue, holder, payload_bytes, scheme, host, port, path),
        name="voltasass-sse-client",
        daemon=True,
    )
    thread.start()

    splitter = _ThinkSplitter()
    visible_parts: list[str] = []
    thought_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    raw_parts: list[str] = []
    status: int | None = None
    saw_sse = False
    worker_error: BaseException | None = None
    stream_error: str | None = None
    cancelled = False
    t_first_token: float | None = None
    t_last_token: float | None = None

    async def emit_thought(text: str) -> None:
        if not text:
            return
        thought_parts.append(text)
        if on_thought is not None:
            await on_thought(text)

    async def emit_text(text: str) -> None:
        if not text:
            return
        visible_parts.append(text)
        if on_text is not None:
            await on_text(text)

    async def feed_content(text: str) -> None:
        if not text:
            return
        for kind, chunk in splitter.feed(text):
            if kind == "thought":
                await emit_thought(chunk)
            else:
                await emit_text(chunk)

    async def process_delta(delta: dict[str, Any]) -> None:
        nonlocal t_first_token, t_last_token
        if delta.get("reasoning_content") or delta.get("reasoning") or delta.get("content") or delta.get("tool_calls"):
            now_t = time.monotonic()
            if t_first_token is None:
                t_first_token = now_t
            t_last_token = now_t
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning:
            await emit_thought(_content_to_text(reasoning))
        if "content" in delta:
            text = _content_to_text(delta.get("content"))
            if text:
                await feed_content(text)
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for fallback, tc in enumerate(tool_calls):
                _merge_tool_call_delta(tool_calls_by_index, tc, fallback)

    async def process_chunk(chunk: dict[str, Any]) -> None:
        nonlocal stream_error
        if chunk.get("usage") is not None:
            _merge_usage(usage, chunk.get("usage"))
        err = chunk.get("error")
        if err:
            stream_error = str(err.get("message") if isinstance(err, dict) else err)
            return
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = choice.get("message")
            if not isinstance(delta, dict):
                if choice.get("text"):
                    delta = {"content": choice.get("text")}
                else:
                    continue
            await process_delta(delta)

    async def flush_splitter() -> None:
        for kind, chunk in splitter.flush():
            if kind == "thought":
                await emit_thought(chunk)
            else:
                await emit_text(chunk)

    try:
        while True:
            if cancel is not None and cancel.is_set():
                cancelled = True
                _close_connection(holder.get("conn"))
                break
            try:
                kind, item = await asyncio.wait_for(queue.get(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            if kind == "done":
                break
            if kind == "headers":
                status_val, _ctype = item if isinstance(item, tuple) else (None, "")
                try:
                    status = int(status_val) if status_val is not None else None
                except Exception:
                    status = None
                continue
            if kind == "error":
                worker_error = item if isinstance(item, BaseException) else RuntimeError(str(item))
                continue
            if kind == "line":
                line_text = (
                    item.decode("utf-8", errors="replace")
                    if isinstance(item, (bytes, bytearray))
                    else str(item)
                )
                stripped = line_text.strip()
                if not stripped:
                    continue
                if stripped.startswith("data:"):
                    saw_sse = True
                    data = stripped[len("data:"):].strip()
                    if data == "[DONE]":
                        continue
                    try:
                        parsed_chunk = json.loads(data)
                    except Exception:
                        continue
                    if isinstance(parsed_chunk, dict):
                        await process_chunk(parsed_chunk)
                elif stripped.startswith(("event:", "id:", "retry:", ":")):
                    continue
                else:
                    raw_parts.append(line_text)
                continue

        if cancel is not None and cancel.is_set():
            cancelled = True
            _close_connection(holder.get("conn"))

        if not cancelled:
            if worker_error is not None:
                raise RuntimeError(
                    f"VoltaSASS chat completion request failed: {worker_error}"
                ) from worker_error
            if stream_error:
                raise RuntimeError(f"VoltaSASS server error: {stream_error}")
            if status is not None and status >= 400:
                body = "".join(raw_parts).strip()
                detail = f": {body[:500]}" if body else ""
                raise RuntimeError(
                    f"VoltaSASS server returned HTTP {status}{detail}"
                )

            if saw_sse:
                await flush_splitter()
            else:
                raw_text = "".join(raw_parts).strip()
                if raw_text:
                    parsed_json: Any = None
                    try:
                        parsed_json = json.loads(raw_text)
                    except Exception:
                        parsed_json = None
                    if isinstance(parsed_json, dict):
                        await process_chunk(parsed_json)
                    elif parsed_json is not None:
                        await feed_content(_content_to_text(parsed_json) or str(parsed_json))
                    else:
                        await feed_content(raw_text)
                await flush_splitter()
        else:
            splitter.discard()
    except BaseException:
        _close_connection(holder.get("conn"))
        raise
    finally:
        if cancelled:
            _close_connection(holder.get("conn"))

    if cancelled:
        # Give the worker a brief chance to notice the closed socket.
        # The socket itself is shut down above, so the peer observes the
        # disconnect even if a blocked readline() on this side (notably
        # on Windows) only unwinds later; the thread is a daemon.
        try:
            await asyncio.to_thread(thread.join, 0.3)
        except Exception:
            pass
    else:
        _close_connection(holder.get("conn"))

    if usage.get("total_tokens", 0) == 0 and (
        usage.get("prompt_tokens", 0) or usage.get("completion_tokens", 0)
    ):
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get(
            "completion_tokens", 0
        )

    assembled = [tool_calls_by_index[k] for k in sorted(tool_calls_by_index)]
    return {
        "content": "".join(visible_parts),
        "reasoning": "".join(thought_parts),
        "tool_calls": assembled,
        "usage": dict(usage),
        "cancelled": cancelled,
        "decode_seconds": round(max(0.0, t_last_token - t_first_token), 4)
        if (t_first_token is not None and t_last_token is not None and t_last_token > t_first_token)
        else 0.0,
    }


