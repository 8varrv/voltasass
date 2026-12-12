"""Async, workspace-sandboxed coding tools for the VoltaSASS ACP agent.

Zero-dependency (Python 3.12 standard library only).  Tools run strictly
inside the session workspace: every path is resolved and checked to
remain under the workspace root before any filesystem access.
``run_command`` races the subprocess against the session cancel event
(and a timeout) so cancellation kills the child immediately.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import signal
import subprocess
from typing import Any

__all__ = [
    "TOOL_DEFINITIONS",
    "TOOL_KINDS",
    "MUTATING_TOOLS",
    "tool_title",
    "tool_locations",
    "execute_tool",
]

MAX_TOOL_OUTPUT_CHARS = 8000
MAX_READ_CHARS = 32000
DEFAULT_COMMAND_TIMEOUT: float = float(os.environ.get("VOLTASASS_CMD_TIMEOUT", "60"))

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (use '.' for root)"}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "line_count": {"type": "integer", "description": "Maximum lines to read (default 200)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "Complete file contents"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact text snippet inside an existing UTF-8 file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "target": {"type": "string", "description": "Exact text to replace"},
                    "replacement": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search UTF-8 text files under the workspace for a substring.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Substring to search for"},
                    "max_matches": {"type": "integer", "description": "Maximum matches (default 40)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the workspace root and return exit_code, stdout, stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"}
                },
                "required": ["command"],
            },
        },
    },
]

TOOL_KINDS: dict[str, str] = {
    "list_dir": "read",
    "read_file": "read",
    "write_file": "edit",
    "edit_file": "edit",
    "search_files": "search",
    "run_command": "execute",
}

_TOOL_KINDS = TOOL_KINDS

MUTATING_TOOLS: set[str] = {"write_file", "edit_file", "run_command"}

_SKIP_SEARCH_DIRS = {".git", "node_modules", "target", ".venv", "__pycache__"}


def _as_arguments(arguments: Any) -> dict[str, Any]:
    return arguments if isinstance(arguments, dict) else {}


def _arg_str(arguments: dict[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        if key in arguments and arguments[key] is not None:
            value = arguments[key]
            return value if isinstance(value, str) else str(value)
    return default


def _arg_int(arguments: dict[str, Any], *keys: str, default: int) -> int:
    for key in keys:
        if key in arguments and arguments[key] is not None:
            value = arguments[key]
            if isinstance(value, bool):
                continue
            try:
                return int(value)  # type: ignore[arg-type]
            except Exception:
                try:
                    return int(float(value))  # type: ignore[arg-type]
                except Exception:
                    continue
    return default


def _resolve_sandboxed(workspace: Path, rel_path: str) -> Path:
    """Resolve *rel_path* under *workspace*, rejecting escapes."""

    root = Path(workspace).resolve()
    raw = str(rel_path or ".").strip() or "."
    candidate = Path(raw)
    combined = candidate if candidate.is_absolute() else (root / candidate)
    resolved = combined.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {rel_path}") from exc
    return resolved


resolve_sandboxed = _resolve_sandboxed


def tool_title(name: str, arguments: dict[str, Any]) -> str:
    """Return a concise human-readable ACP tool-call title."""

    args = _as_arguments(arguments)
    tool = str(name or "")
    if tool == "list_dir":
        path = _arg_str(args, "path", default=".") or "."
        return f"List {path}"
    if tool == "read_file":
        return f"Read {_arg_str(args, 'path', default='')}"
    if tool == "write_file":
        return f"Write {_arg_str(args, 'path', default='')}"
    if tool == "edit_file":
        return f"Edit {_arg_str(args, 'path', default='')}"
    if tool == "search_files":
        return f"Search for {_arg_str(args, 'query', 'pattern', default='')}"
    if tool == "run_command":
        command = _arg_str(args, "command", "cmd", default="").strip()
        return f"Run {command}"
    return tool


def tool_locations(
    workspace: Path, name: str, arguments: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return ACP v1 ``ToolCallLocation`` entries for *name*, when applicable."""

    args = _as_arguments(arguments)
    tool = str(name or "")
    if tool not in ("list_dir", "read_file", "write_file", "edit_file"):
        return []
    raw_path = _arg_str(args, "path", default=".")
    try:
        target = _resolve_sandboxed(Path(workspace), raw_path)
    except Exception:
        return []
    location: dict[str, Any] = {"path": str(target)}
    if tool == "read_file":
        start_line = _arg_int(args, "start_line", "startLine", default=1)
        location["line"] = max(1, start_line)
    return [location]


def _text_content(output: str) -> list[dict[str, Any]]:
    return [{"type": "content", "content": {"type": "text", "text": output}}]


def _result(
    ok: bool,
    output: str,
    *,
    content: list[dict[str, Any]] | None = None,
    locations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "ok": bool(ok),
        "output": output,
        "content": content if content is not None else _text_content(output),
        "locations": locations if locations is not None else [],
    }


def _success(
    workspace: Path,
    name: str,
    arguments: dict[str, Any],
    output: str,
    *,
    content: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return _result(
        True,
        output,
        content=content,
        locations=tool_locations(workspace, name, arguments),
    )


def _cancelled_result(message: str = "ERROR: cancelled") -> dict[str, Any]:
    return _result(False, message)


def _truncate(text: str, limit: int) -> str:
    if len(text) > limit:
        return text[:limit] + "\n...(truncated)"
    return text


def _swallow_task_result(task: "asyncio.Task[Any]") -> None:
    if task.cancelled():
        return
    try:
        task.result()
    except Exception:
        pass


def _kill_windows_process_tree(pid: int) -> bool:
    """Terminate *pid* and descendants via Win32 Toolhelp + TerminateProcess.

    This is far faster than shelling out to ``taskkill`` (which can take
    seconds on some Windows installs).  Returns True when the tree was
    enumerated and termination was attempted.
    """

    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32

        class PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", ctypes.c_ulong),
                ("cntUsage", ctypes.c_ulong),
                ("th32ProcessID", ctypes.c_ulong),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                ("th32ModuleID", ctypes.c_ulong),
                ("cntThreads", ctypes.c_ulong),
                ("th32ParentProcessID", ctypes.c_ulong),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", ctypes.c_ulong),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        kernel32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]

        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
        if not snapshot or snapshot == ctypes.c_void_p(-1).value:
            return False
        entries: list[tuple[int, int]] = []
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(entry)
            snap_handle = ctypes.c_void_p(snapshot)
            if kernel32.Process32FirstW(snap_handle, ctypes.byref(entry)):
                while True:
                    entries.append((int(entry.th32ProcessID), int(entry.th32ParentProcessID)))
                    if not kernel32.Process32NextW(snap_handle, ctypes.byref(entry)):
                        break
        finally:
            try:
                kernel32.CloseHandle(ctypes.c_void_p(snapshot))
            except Exception:
                pass

        children: dict[int, list[int]] = {}
        for child_pid, parent_pid in entries:
            children.setdefault(parent_pid, []).append(child_pid)

        order: list[int] = []
        seen: set[int] = set()
        stack: list[int] = [int(pid)]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            stack.extend(children.get(current, []))

        root_terminated = False
        for target_pid in reversed(order):
            handle = kernel32.OpenProcess(0x0001, False, target_pid)  # PROCESS_TERMINATE
            if handle:
                try:
                    kernel32.TerminateProcess(ctypes.c_void_p(handle), 1)
                    if target_pid == int(pid):
                        root_terminated = True
                except Exception:
                    pass
                finally:
                    try:
                        kernel32.CloseHandle(ctypes.c_void_p(handle))
                    except Exception:
                        pass
        return root_terminated
    except Exception:
        return False


def _kill_process_tree(proc: Any) -> None:
    """Kill *proc* and its children so inherited pipes close promptly.

    Killing only the shell (``cmd.exe`` / ``sh``) leaves grandchildren
    such as ``ping``/``sleep`` holding stdout/stderr, which would block
    ``communicate()`` until they exit on their own.
    """

    if proc is None:
        return
    try:
        if getattr(proc, "returncode", None) is not None:
            return
    except Exception:
        pass
    pid = getattr(proc, "pid", None)
    if os.name == "nt" and pid:
        if _kill_windows_process_tree(int(pid)):
            return
        try:
            proc.kill()
        except Exception:
            pass
        return
    elif pid and os.name != "nt":
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


async def _run_command(
    workspace: Path,
    arguments: dict[str, Any],
    cancel: asyncio.Event,
) -> dict[str, Any]:
    command = _arg_str(arguments, "command", "cmd", default="").strip()
    if not command:
        return _result(False, "ERROR: empty command")
    if cancel is not None and cancel.is_set():
        return _cancelled_result()

    # Optional per-call timeout arguments take precedence; otherwise the
    # module-level DEFAULT_COMMAND_TIMEOUT (patchable / env-derived).
    timeout: float = float(DEFAULT_COMMAND_TIMEOUT)
    for key in ("timeout", "timeout_seconds"):
        if key in arguments and arguments[key] is not None:
            try:
                timeout = float(arguments[key])  # type: ignore[arg-type]
            except Exception:
                pass
            break
    if timeout <= 0:
        timeout = float(DEFAULT_COMMAND_TIMEOUT) if DEFAULT_COMMAND_TIMEOUT > 0 else 60.0

    if os.name == "nt":
        argv = ["cmd.exe", "/c", command]
    else:
        argv = ["/bin/sh", "-c", command]

    popen_kwargs: dict[str, Any] = {
        "cwd": str(workspace),
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = int(
            getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0
        ) | int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) or 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(*argv, **popen_kwargs)
    except Exception as exc:
        return _result(False, f"ERROR: {exc}")

    communicate_task = asyncio.ensure_future(proc.communicate())
    # Retrieve any terminal exception whenever the task eventually
    # finishes so an abandoned communicate() never logs warnings.
    communicate_task.add_done_callback(_swallow_task_result)
    cancel_task: asyncio.Task[bool] | None = None
    if cancel is not None:
        cancel_task = asyncio.ensure_future(cancel.wait())

    stdout_bytes = b""
    stderr_bytes = b""
    cancelled = False
    timed_out = False
    try:
        wait_tasks = {communicate_task}
        if cancel_task is not None:
            wait_tasks.add(cancel_task)
        done, _pending = await asyncio.wait(
            wait_tasks,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if communicate_task in done:
            if not communicate_task.cancelled():
                try:
                    out, err = communicate_task.result()
                    stdout_bytes, stderr_bytes = out or b"", err or b""
                except Exception:
                    pass
        elif cancel_task is not None and cancel_task in done and cancel.is_set():
            cancelled = True
        else:
            # asyncio.wait timed out with neither task complete.
            if cancel is not None and cancel.is_set():
                cancelled = True
            else:
                timed_out = True

        if cancelled or timed_out:
            await asyncio.to_thread(_kill_process_tree, proc)
            # asyncio.wait (unlike awaiting the task) never propagates a
            # cancelled communicate() into this coroutine.
            done2, _pending2 = await asyncio.wait({communicate_task}, timeout=2)
            if communicate_task in done2 and not communicate_task.cancelled():
                try:
                    out, err = communicate_task.result()
                    stdout_bytes, stderr_bytes = out or b"", err or b""
                except Exception:
                    pass
            if proc.returncode is None:
                wait_task = asyncio.ensure_future(proc.wait())
                wait_task.add_done_callback(_swallow_task_result)
                done3, _pending3 = await asyncio.wait({wait_task}, timeout=1)
                if wait_task not in done3:
                    wait_task.cancel()
    except asyncio.CancelledError:
        _kill_process_tree(proc)
        raise
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()

    stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
    stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
    returncode = proc.returncode

    parts: list[str] = [f"exit_code={returncode}"]
    if stdout:
        parts.append(f"--- stdout ---\n{stdout}")
    if stderr:
        parts.append(f"--- stderr ---\n{stderr}")
    if cancelled:
        parts.append("ERROR: cancelled")
    elif timed_out:
        parts.append(f"ERROR: command timed out after {timeout:g}s")
    output = _truncate("\n".join(parts), MAX_TOOL_OUTPUT_CHARS)
    ok = (returncode == 0) and not cancelled and not timed_out
    return _result(ok, output)


async def execute_tool(
    workspace: Path,
    name: str,
    arguments: dict[str, Any],
    cancel: asyncio.Event,
) -> dict[str, Any]:
    """Execute one tool inside *workspace* and return an ACP-ready result.

    Returns ``{"ok": bool, "output": str, "content": [...],
    "locations": [...]}``.  ``write_file``/``edit_file`` successes carry
    ACP diff content; other tools carry text content.  All paths are
    sandboxed to *workspace*.
    """

    workspace_path = Path(workspace)
    args = _as_arguments(arguments)
    tool = str(name or "")

    if cancel is not None and cancel.is_set():
        return _cancelled_result()

    try:
        if tool == "list_dir":
            raw = _arg_str(args, "path", default=".")
            target = _resolve_sandboxed(workspace_path, raw)
            if not target.is_dir():
                return _result(False, f"ERROR: directory not found: {raw}")
            try:
                entries = sorted(
                    target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
                )
            except Exception as exc:
                return _result(False, f"ERROR: {exc}")
            lines = [
                f"{entry.name}/" if entry.is_dir() else entry.name
                for entry in entries[:200]
            ]
            output = "\n".join(lines) or "(empty)"
            return _success(workspace_path, tool, args, output)

        if tool == "read_file":
            raw = _arg_str(args, "path", default="")
            target = _resolve_sandboxed(workspace_path, raw)
            if not target.is_file():
                return _result(False, f"ERROR: file not found: {raw}")
            start = max(
                1,
                _arg_int(
                    args, "start_line", "startLine", "line_start", "offset", default=1
                ),
            )
            count = max(
                1,
                min(
                    1000,
                    _arg_int(args, "line_count", "lineCount", "count", default=200),
                ),
            )
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            selected = lines[start - 1 : start - 1 + count]
            text = "\n".join(f"{start + i}: {line}" for i, line in enumerate(selected))
            output = _truncate(text, MAX_READ_CHARS)
            return _success(workspace_path, tool, args, output)

        if tool == "write_file":
            raw = _arg_str(args, "path", default="")
            target = _resolve_sandboxed(workspace_path, raw)
            content = _arg_str(args, "content", "text", default="")
            old_text = ""
            if target.is_file():
                try:
                    old_text = target.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    old_text = ""
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            output = f"OK: wrote {raw} ({len(content)} chars)"
            diff_content = [
                {
                    "type": "diff",
                    "path": str(target),
                    "oldText": old_text,
                    "newText": content,
                }
            ]
            return _success(workspace_path, tool, args, output, content=diff_content)

        if tool == "edit_file":
            raw = _arg_str(args, "path", default="")
            target = _resolve_sandboxed(workspace_path, raw)
            if not target.is_file():
                return _result(False, f"ERROR: file not found: {raw}")
            old_snippet = _arg_str(
                args, "target", "old_text", "oldText", "old", default=""
            )
            replacement = _arg_str(
                args, "replacement", "new_text", "newText", "new", default=""
            )
            old_text = target.read_text(encoding="utf-8", errors="replace")
            if not old_snippet or old_snippet not in old_text:
                return _result(
                    False, f"ERROR: target snippet not found in {raw}"
                )
            new_text = old_text.replace(old_snippet, replacement, 1)
            target.write_text(new_text, encoding="utf-8")
            output = f"OK: edited {raw}"
            diff_content = [
                {
                    "type": "diff",
                    "path": str(target),
                    "oldText": old_text,
                    "newText": new_text,
                }
            ]
            return _success(workspace_path, tool, args, output, content=diff_content)

        if tool == "search_files":
            query = _arg_str(args, "query", "pattern", "q", default="")
            if not query:
                return _result(False, "ERROR: query cannot be empty")
            limit = max(
                1,
                min(
                    100,
                    _arg_int(args, "max_matches", "maxMatches", "limit", default=40),
                ),
            )
            root = workspace_path.resolve()
            matches: list[str] = []
            for dirpath, dirnames, filenames in os.walk(root):
                if cancel is not None and cancel.is_set():
                    return _cancelled_result()
                dirnames[:] = [d for d in dirnames if d not in _SKIP_SEARCH_DIRS]
                for fname in filenames:
                    fpath = Path(dirpath) / fname
                    try:
                        if fpath.stat().st_size > 512 * 1024:
                            continue
                    except Exception:
                        continue
                    try:
                        content = fpath.read_text(encoding="utf-8")
                    except Exception:
                        continue
                    try:
                        rel = fpath.relative_to(root).as_posix()
                    except Exception:
                        rel = fpath.as_posix()
                    for idx, line in enumerate(content.splitlines(), 1):
                        if query in line:
                            matches.append(f"{rel}:{idx}: {line.strip()[:200]}")
                            if len(matches) >= limit:
                                output = "\n".join(matches)
                                return _success(workspace_path, tool, args, output)
            output = "\n".join(matches) or "(no matches)"
            return _success(workspace_path, tool, args, output)

        if tool == "run_command":
            return await _run_command(workspace_path, args, cancel)

        return _result(False, f"ERROR: unknown tool '{tool}'")
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return _result(False, f"ERROR: {exc}")
