"""Bidirectional JSON-RPC 2.0 over stdio (NDJSON) -- stdlib only.

Wire format: one compact JSON object per line, UTF-8, LF (``\\n``) only,
flushed immediately.  Nothing except JSON-RPC frames is ever written to
stdout; all diagnostics go to stderr.

Reading uses a dedicated background thread pushing lines into an
``asyncio.Queue``.  This avoids ``asyncio`` pipe-transport stdio, which
is unreliable on Windows (ProactorEventLoop does not support pipe stdio
well), and avoids blocking the event loop on ``sys.stdin.buffer``.

The transport supports:
  * incoming requests (message with ``id``)  -> handler result / error
  * incoming notifications (no ``id``)       -> handler, no response
  * outgoing notifications                   -> ``send_notification``
  * outgoing requests (e.g. ``session/request_permission``)
    with response correlation by ``id``       -> ``send_request``
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import threading
import traceback
from typing import Any, Awaitable, Callable

__all__ = [
    "JsonRpcError",
    "StdioTransport",
    "JsonRpcTransport",
    "Connection",
    "RpcConnection",
    "PARSE_ERROR",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "INVALID_PARAMS",
    "INTERNAL_ERROR",
]

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


def _log(message: str) -> None:
    try:
        print(f"[voltasass-acp] {message}", file=sys.stderr, flush=True)
    except Exception:
        pass


class JsonRpcError(Exception):
    """A JSON-RPC 2.0 error object (code/message/data)."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error

    # -- constructors for the standard codes -------------------------------

    @classmethod
    def parse_error(cls, data: Any = None) -> "JsonRpcError":
        return cls(PARSE_ERROR, "Parse error", data)

    @classmethod
    def invalid_request(cls, data: Any = None) -> "JsonRpcError":
        return cls(INVALID_REQUEST, "Invalid Request", data)

    @classmethod
    def method_not_found(cls, method: Any = None, data: Any = None) -> "JsonRpcError":
        message = "Method not found"
        if method is not None:
            message = f"Method not found: {method}"
        return cls(METHOD_NOT_FOUND, message, data)

    @classmethod
    def invalid_params(cls, data: Any = None, message: str = "Invalid params") -> "JsonRpcError":
        # Allow JsonRpcError.invalid_params({"message": "..."}) style (the
        # historical acp SDK style) as well as invalid_params("msg").
        if isinstance(data, str) and message == "Invalid params":
            return cls(INVALID_PARAMS, data)
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            return cls(INVALID_PARAMS, data["message"], data)
        return cls(INVALID_PARAMS, message, data)

    @classmethod
    def internal_error(cls, data: Any = None, message: str = "Internal error") -> "JsonRpcError":
        if isinstance(data, str) and message == "Internal error":
            return cls(INTERNAL_ERROR, data)
        return cls(INTERNAL_ERROR, message, data)


# Handler signature: handler(params) -> result (sync or async).
Handler = Callable[[Any], Any]


class StdioTransport:
    """JSON-RPC 2.0 peer speaking NDJSON on binary stdin/stdout."""

    def __init__(
        self,
        input_stream: Any = None,
        output_stream: Any = None,
        *,
        stdin: Any = None,
        stdout: Any = None,
        handlers: dict[str, Handler] | None = None,
    ) -> None:
        # Resolve streams lazily-ish: default to the real stdio buffers.
        self._input = input_stream if input_stream is not None else stdin
        self._output = output_stream if output_stream is not None else stdout
        self.handlers: dict[str, Handler] = {}
        if handlers:
            self.handlers.update(handlers)
        self._pending: dict[Any, "asyncio.Future[Any]"] = {}
        self._next_request_id = 1
        self._write_lock: asyncio.Lock | None = None
        self._write_lock_loop: asyncio.AbstractEventLoop | None = None
        self._handler_tasks: set["asyncio.Task[Any]"] = set()
        self.eof_event = asyncio.Event()
        self._closed = False

    # -- stream accessors (resolved at use time so tests can redirect) ----

    @property
    def input_stream(self) -> Any:
        if self._input is None:
            self._input = sys.stdin.buffer
        return self._input

    @property
    def output_stream(self) -> Any:
        if self._output is None:
            self._output = sys.stdout.buffer
        return self._output

    # -- handler registration ---------------------------------------------

    def register(self, method: str, handler: Handler) -> Handler:
        self.handlers[method] = handler
        return handler

    # Aliases (other code / tests may use any of these names).
    set_handler = register
    on = register
    add_handler = register
    handle = register

    def register_handlers(self, handlers: dict[str, Handler]) -> None:
        self.handlers.update(handlers)

    # -- locking ------------------------------------------------------------

    def _get_write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._write_lock is None or self._write_lock_loop is not loop:
            self._write_lock = asyncio.Lock()
            self._write_lock_loop = loop
        return self._write_lock

    # -- sending --------------------------------------------------------------

    async def _send_raw(self, obj: dict[str, Any]) -> None:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        lock = self._get_write_lock()
        async with lock:
            stream = self.output_stream
            try:
                stream.write(data)
            except TypeError:
                # Text-mode stream (should not happen for real stdio).
                stream.write(data.decode("utf-8"))
            try:
                result = stream.flush()
                if inspect.isawaitable(result):
                    await result
            except (BrokenPipeError, OSError, ValueError) as exc:
                _log(f"stdout write failed: {exc}")
                raise

    async def send_notification(self, method: str, params: Any = None) -> None:
        frame: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        try:
            await self._send_raw(frame)
        except (BrokenPipeError, OSError, ValueError) as exc:
            _log(f"failed to send notification {method}: {exc}")

    # Aliases.
    notify = send_notification
    send_notify = send_notification

    async def session_update(self, session_id: str, update: Any) -> None:
        await self.send_notification(
            "session/update", {"sessionId": session_id, "update": update}
        )

    async def send_request(
        self, method: str, params: Any = None, timeout: float | None = None
    ) -> Any:
        """Send a server->client request and await its correlated response.

        Raises JsonRpcError on an error response, asyncio.TimeoutError on
        timeout, and propagates CancelledError (removing the pending entry).
        """
        request_id = self._next_request_id
        self._next_request_id += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[request_id] = future
        frame: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            frame["params"] = params
        try:
            await self._send_raw(frame)
        except BaseException:
            self._pending.pop(request_id, None)
            raise
        try:
            if timeout is not None:
                return await asyncio.wait_for(asyncio.shield(future), timeout=timeout)
            return await future
        except BaseException:
            self._pending.pop(request_id, None)
            raise
        finally:
            self._pending.pop(request_id, None)

    # Aliases.
    request = send_request
    call = send_request

    async def send_response(self, request_id: Any, result: Any) -> None:
        try:
            await self._send_raw(
                {"jsonrpc": "2.0", "id": request_id, "result": result}
            )
        except (BrokenPipeError, OSError, ValueError) as exc:
            _log(f"failed to send response id={request_id!r}: {exc}")

    async def send_error(
        self,
        request_id: Any,
        code: int,
        message: str,
        data: Any = None,
    ) -> None:
        error: dict[str, Any] = {"code": int(code), "message": str(message)}
        if data is not None:
            error["data"] = data
        try:
            await self._send_raw(
                {"jsonrpc": "2.0", "id": request_id, "error": error}
            )
        except (BrokenPipeError, OSError, ValueError) as exc:
            _log(f"failed to send error id={request_id!r}: {exc}")

    async def _send_jsonrpc_error(self, request_id: Any, err: JsonRpcError) -> None:
        await self.send_error(request_id, err.code, err.message, err.data)

    # -- reading --------------------------------------------------------------

    def _reader_thread_main(self, queue: "asyncio.Queue[bytes | None]", loop: asyncio.AbstractEventLoop) -> None:
        stream = self.input_stream
        try:
            while True:
                try:
                    line = stream.readline()
                except (OSError, ValueError) as exc:
                    _log(f"stdin read failed: {exc}")
                    break
                if not line:
                    break
                if isinstance(line, str):
                    line = line.encode("utf-8")
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, line)
                except RuntimeError:
                    break
        except Exception:
            _log("stdin reader thread crashed:\n" + traceback.format_exc())
        finally:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass

    async def run(self) -> None:
        """Serve until stdin EOF.  In-flight handlers are awaited on EOF
        (the agent layer can cancel them via :meth:`cancel_handler_tasks`
        when it needs a prompt shutdown on EOF/signal)."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        reader = threading.Thread(
            target=self._reader_thread_main,
            args=(queue, loop),
            name="voltasass-acp-stdin-reader",
            daemon=True,
        )
        reader.start()
        try:
            while True:
                line = await queue.get()
                if line is None:
                    break
                if not line.strip():
                    continue
                task = asyncio.create_task(self._handle_raw(line))
                self._handler_tasks.add(task)
                task.add_done_callback(self._handler_tasks.discard)
        finally:
            self.eof_event.set()
            # Fail any server->client requests still awaiting a response:
            # their peer is gone.
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(
                        JsonRpcError(INTERNAL_ERROR, "Transport closed (EOF)")
                    )
            self._pending.clear()
            if self._handler_tasks:
                await asyncio.gather(
                    *list(self._handler_tasks), return_exceptions=True
                )
            self._closed = True

    # Aliases.
    serve = run
    start = run

    def cancel_handler_tasks(self) -> None:
        for task in list(self._handler_tasks):
            if not task.done():
                task.cancel()

    async def close(self) -> None:
        self._closed = True
        self.eof_event.set()
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(JsonRpcError(INTERNAL_ERROR, "Transport closed"))
        self._pending.clear()

    # -- dispatch ---------------------------------------------------------------

    async def _handle_raw(self, line: bytes) -> None:
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError:
            await self._send_jsonrpc_error(None, JsonRpcError.parse_error())
            return
        try:
            message = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            await self._send_jsonrpc_error(None, JsonRpcError.parse_error())
            return

        if not isinstance(message, dict):
            await self._send_jsonrpc_error(None, JsonRpcError.invalid_request())
            return

        # Response to one of our outgoing requests?
        if "method" not in message:
            if "id" in message and ("result" in message or "error" in message):
                self._handle_response(message)
                return
            await self._send_jsonrpc_error(
                message.get("id"), JsonRpcError.invalid_request()
            )
            return

        method = message.get("method")
        has_id = "id" in message
        request_id = message.get("id")
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str) or not method:
            await self._send_jsonrpc_error(
                request_id if has_id else None,
                JsonRpcError.invalid_request(),
            )
            return

        params = message.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            # ACP params are objects; tolerate arrays by wrapping is wrong
            # for handlers expecting objects, so reject requests cleanly.
            if has_id:
                await self._send_jsonrpc_error(
                    request_id, JsonRpcError.invalid_params()
                )
            else:
                _log(f"ignoring notification {method!r} with non-object params")
            return

        handler = self.handlers.get(method)
        if handler is None:
            if has_id:
                await self._send_jsonrpc_error(
                    request_id, JsonRpcError.method_not_found(method)
                )
            else:
                _log(f"ignoring unknown notification {method!r}")
            return

        try:
            result = handler(params)
            if inspect.isawaitable(result):
                result = await result
        except JsonRpcError as err:
            if has_id:
                await self._send_jsonrpc_error(request_id, err)
            else:
                _log(f"notification {method!r} failed: {err.code} {err.message}")
            return
        except asyncio.CancelledError:
            # Shutdown / EOF cancellation: never answer a dead peer, and
            # let the cancellation propagate to transport.run()'s gather.
            raise
        except Exception:
            _log(f"handler for {method!r} raised:\n" + traceback.format_exc())
            if has_id:
                await self._send_jsonrpc_error(
                    request_id,
                    JsonRpcError(
                        INTERNAL_ERROR,
                        "Internal error",
                        {"message": "Internal error"},
                    ),
                )
            return

        if has_id:
            await self.send_response(request_id, result)

    def _handle_response(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        future = self._pending.pop(request_id, None)
        if future is None or future.done():
            _log(f"ignoring unmatched response id={request_id!r}")
            return
        if "error" in message and isinstance(message.get("error"), dict):
            err = message["error"]
            future.set_exception(
                JsonRpcError(
                    int(err.get("code", INTERNAL_ERROR)),
                    str(err.get("message", "Error")),
                    err.get("data"),
                )
            )
        else:
            future.set_result(message.get("result"))


# Aliases for convenience / backwards compatibility.
JsonRpcTransport = StdioTransport
Connection = StdioTransport
RpcConnection = StdioTransport
