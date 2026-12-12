"""VoltaSASS server lifecycle management and SSE chat client.

Zero-dependency (Python 3.12 standard library only) backend used by the
VoltaSASS ACP agent: discovers local models, decides whether a VoltaSASS
server is already serving a model (without mistaking an unrelated service
on the same port for VoltaSASS), auto-starts ``voltasass-server`` when
needed, and streams OpenAI-compatible chat completions including SSE,
``<think>`` reasoning, and streamed tool calls.
"""

from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit
import urllib.error
import urllib.request

__all__ = [
    "DEFAULT_ROOT",
    "DEFAULT_URL",
    "DEFAULT_START_TIMEOUT",
    "ServerManager",
    "discover_models",
    "preferred_default_model",
    "stream_chat_completion",
]

DEFAULT_ROOT: Path = Path(
    os.environ.get(
        "VOLTASASS_ROOT",
        str(Path(__file__).resolve().parent.parent.parent),
    )
)
DEFAULT_URL: str = os.environ.get("VOLTASASS_URL", "http://127.0.0.1:18080").rstrip("/")
DEFAULT_START_TIMEOUT: float = float(os.environ.get("VOLTASASS_START_TIMEOUT", "120"))

_PREFERRED_MODELS = (
    "Qwen4-35B-A3B-IQ4_XS",
    "Qwen3.8-27B-Uncensored-IQ4_XS",
    "Qwen3-8B",
    "Qwen3-0.6B",
)


def _env_is_one(name: str) -> bool:
    return os.environ.get(name) == "1"


def _skip_autostart() -> bool:
    return _env_is_one("VOLTASASS_SKIP_AUTOSTART")


def _allow_external() -> bool:
    return _env_is_one("VOLTASASS_ALLOW_EXTERNAL")


def _is_foreign_health(health: Any) -> bool:
    """Return True when *health* describes a non-VoltaSASS service.

    A service is foreign when its health payload carries a ``service``
    field that is present and is not ``"voltasass"``.  The real
    VoltaSASS server's ``/health`` payload has no ``service`` field
    (``{"status":"ok","backend":...,"model":...}``), so absence of the
    field is treated as VoltaSASS-compatible.  ``VOLTASASS_SKIP_AUTOSTART``
    (mock/external servers used by E2E tests) and
    ``VOLTASASS_ALLOW_EXTERNAL`` both bypass the foreign check.
    """

    if _skip_autostart() or _allow_external():
        return False
    if not isinstance(health, dict):
        return False
    service = health.get("service")
    if service is None:
        return False
    service_str = str(service).strip()
    if not service_str:
        return False
    return service_str.lower() != "voltasass"


# Backwards/forward-compatible alias.
_is_foreign_service = _is_foreign_health
is_foreign_health = _is_foreign_health


def _health_is_usable(health: Any) -> bool:
    """True when *health* means a (non-foreign) VoltaSASS server answers."""

    if health is None:
        return False
    if health is True:
        return True
    if isinstance(health, dict):
        return not _is_foreign_health(health)
    return bool(health)


_is_usable_health = _health_is_usable
_is_voltasass_health = _health_is_usable


def _inspect_health(base_url: str, timeout: float = 0.75) -> dict[str, Any] | None:
    """GET ``<base_url>/health`` and parse JSON if possible.

    Returns the parsed JSON object on a 2xx response, ``{}`` for a 2xx
    response whose body is not a JSON object, and ``None`` when the
    server is unreachable or returns a non-2xx status.
    """

    if not base_url:
        return None
    url = str(base_url).rstrip("/")
    if not url.endswith("/health"):
        url = f"{url}/health"
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status is not None and not (200 <= int(status) < 300):
                return None
            raw = resp.read()
    except Exception:
        return None
    if not raw:
        return {}
    try:
        text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    except Exception:
        return {}
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except Exception:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {"value": parsed}


def _http_json(url: str, timeout: float = 0.75) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    api_key = os.environ.get("VOLTASASS_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, method="GET", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _live_server_models(base_url: str, timeout: float = 0.75) -> list[str]:
    if not base_url:
        return []
    data = _http_json(f"{str(base_url).rstrip('/')}/v1/models", timeout=timeout)
    if not data:
        return []
    items = data.get("data")
    if not isinstance(items, list):
        return []
    models: list[str] = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
            models.append(item["id"].strip())
    return models


live_server_models = _live_server_models


def _find_dflash2(stem: str, dflash_dirs: list[Path]) -> str | None:
    """Find the ``*-DFlash2`` directory belonging to a GGUF *stem*.

    Matches an exact ``<stem>-DFlash2`` directory first, otherwise the
    longest ``<base>-DFlash2`` whose base is a dash-prefix of the stem
    (e.g. ``Qwen4-35B-A3B-IQ4_XS.gguf`` -> ``Qwen4-35B-A3B-DFlash2`` and
    ``Qwen3.8-27B-Uncensored-IQ4_XS.gguf`` -> ``Qwen3.8-27B-DFlash2``).
    """

    best: Path | None = None
    best_base_len = -1
    for cand in dflash_dirs:
        if not cand.name.endswith("-DFlash2"):
            continue
        base = cand.name[: -len("-DFlash2")]
        if stem == base or stem.startswith(base + "-"):
            if len(base) > best_base_len:
                best = cand
                best_base_len = len(base)
    return str(best) if best is not None else None


def _scan_local_models(root: Path) -> dict[str, dict[str, Any]]:
    """Scan ``<root>/models`` (or ``VOLTASASS_MODELS_DIR``) without network."""

    found: dict[str, dict[str, Any]] = {}
    models_dir = Path(os.environ.get("VOLTASASS_MODELS_DIR", str(Path(root) / "models")))
    try:
        if not models_dir.is_dir():
            return found
    except Exception:
        return found

    try:
        children = list(models_dir.iterdir())
    except Exception:
        return found
    dflash_dirs = [
        p for p in children if _is_dir_safe(p) and p.name.endswith("-DFlash2")
    ]

    # GGUF checkpoints (hybrid models), optionally with a DFlash2 dir.
    try:
        ggufs = sorted(models_dir.glob("*.gguf"), key=lambda p: p.name.lower())
    except Exception:
        ggufs = []
    for gguf in ggufs:
        model_id = gguf.stem
        if not model_id:
            continue
        dflash = _find_dflash2(model_id, dflash_dirs)
        try:
            size_gb = gguf.stat().st_size / (1024**3)
            description = f"GGUF ({size_gb:.1f} GB)"
        except Exception:
            description = "GGUF"
        found[model_id] = {
            "id": model_id,
            "name": model_id,
            "description": description,
            "kind": "gguf",
            "path": str(gguf),
            "vpack": None,
            "dflash2": dflash,
        }

    # Dense safetensors model dirs, optionally with a ``<id>-vpack`` dir.
    dense_dirs = sorted(children, key=lambda p: p.name.lower())
    for child in dense_dirs:
        if not _is_dir_safe(child):
            continue
        if child.name.endswith("-vpack") or child.name.endswith("-DFlash2"):
            continue
        if not (child / "config.json").is_file():
            continue
        model_id = child.name
        vpack_dir = models_dir / f"{model_id}-vpack"
        vpack = str(vpack_dir) if _is_dir_safe(vpack_dir) else None
        if model_id in found:
            # A GGUF and a dense dir sharing an id are not expected; keep
            # the first (GGUF) entry and only fill gaps.
            if found[model_id].get("vpack") is None and vpack is not None:
                found[model_id]["vpack"] = vpack
            continue
        found[model_id] = {
            "id": model_id,
            "name": model_id,
            "description": "Safetensors + vpack" if vpack else "Safetensors",
            "kind": "dense",
            "path": str(child),
            "vpack": vpack,
            "dflash2": None,
        }
    return found


def _is_dir_safe(path: Path) -> bool:
    try:
        return path.is_dir()
    except Exception:
        return False


def discover_models(root: Path, base_url: str) -> list[dict[str, Any]]:
    """Return local VoltaSASS models from a running server and models dir.

    Live models are only taken from ``base_url`` when its ``/health``
    response is usable and not a foreign service (see
    :func:`_is_foreign_health`), or when ``VOLTASASS_SKIP_AUTOSTART=1``
    (mock/external servers used by E2E tests).  Each returned dict has
    keys ``id``, ``name``, ``description``, ``kind``, ``path``,
    ``vpack`` and ``dflash2``.  A single fallback entry is returned when
    nothing is found.
    """

    root = Path(root)
    found: dict[str, dict[str, Any]] = {}

    allow_live = False
    if base_url:
        if _skip_autostart():
            allow_live = True
        else:
            health = _inspect_health(str(base_url).rstrip("/"))
            if _health_is_usable(health):
                allow_live = True

    if allow_live:
        for model_id in _live_server_models(str(base_url).rstrip("/")):
            found[model_id] = {
                "id": model_id,
                "name": f"{model_id} (running)",
                "description": f"Loaded on {base_url}",
                "kind": "live",
                "path": None,
                "vpack": None,
                "dflash2": None,
            }

    for model_id, entry in _scan_local_models(root).items():
        if model_id in found:
            # Keep the "(running)" live naming, but expose the on-disk
            # location/backing artefacts for auto-starting.
            for key in ("kind", "path", "vpack", "dflash2"):
                found[model_id][key] = entry.get(key)
        else:
            found[model_id] = entry

    if not found:
        fallback = os.environ.get("VOLTASASS_MODEL", "Qwen4-35B-A3B-IQ4_XS")
        found[fallback] = {
            "id": fallback,
            "name": fallback,
            "description": "Default VoltaSASS model",
            "kind": "default",
            "path": None,
            "vpack": None,
            "dflash2": None,
        }
    return list(found.values())


def preferred_default_model(models: list[dict[str, Any]]) -> str:
    """Pick the model id to default to from *models*."""

    override = os.environ.get("VOLTASASS_MODEL", "").strip()
    entries = [m for m in (models or []) if isinstance(m, dict) and m.get("id")]
    if override and any(m.get("id") == override for m in entries):
        return override
    for entry in entries:
        if entry.get("kind") == "live":
            return str(entry["id"])
    for preferred in _PREFERRED_MODELS:
        if any(m.get("id") == preferred for m in entries):
            return preferred
    if entries:
        return str(entries[0]["id"])
    return override or _PREFERRED_MODELS[0]


_preferred_default_model = preferred_default_model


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
