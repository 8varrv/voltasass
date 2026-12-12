"""End-to-end ACP tests for VoltaSASS (scripts/voltasass_acp.py).

Spawns the real agent as a subprocess (``python -u scripts/voltasass_acp.py``)
over real stdio NDJSON, backed by a local mock OpenAI-compatible HTTP server
supporting SSE streaming chat completions (``<think>`` + visible text +
streamed ``tool_calls``), ``/v1/models`` and ``/health``.

Uses only the Python 3.12 standard library. Run with either:

    python -m unittest scripts.test_voltasass_acp
    python scripts/test_voltasass_acp.py
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPTS_DIR)
AGENT_SCRIPT = os.path.join(SCRIPTS_DIR, "voltasass_acp.py")

MOCK_MODEL = "mock-model"
SLOW_MARKER = "__VOLTASASS_SLOW__"
TOOL_CALL_ID = "call_e2e_1"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _pick(obj, *keys):
    if isinstance(obj, dict):
        for key in keys:
            if key in obj:
                return obj[key]
    return None


def _flatten_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_flatten_content(part) for part in content)
    if isinstance(content, dict):
        text = _pick(content, "text", "content")
        return _flatten_content(text) if text is not None else ""
    return str(content)


def _dedup(values):
    seen = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return seen


def _ids_from_entries(entries):
    ids = []
    for entry in entries or []:
        if isinstance(entry, str):
            ids.append(entry)
        elif isinstance(entry, dict):
            value = _pick(entry, "id", "value", "modelId", "model_id", "name")
            if value:
                ids.append(value)
    return ids


def _config_option_values(result, category):
    """Values of the config option whose category/id contains ``category``."""
    values = []
    options = _pick(result, "configOptions", "config_options") or []
    if not isinstance(options, list):
        return values
    for opt in options:
        if not isinstance(opt, dict):
            continue
        label = str(_pick(opt, "category", "id", "name") or "").lower()
        if category in label:
            values.extend(_ids_from_entries(_pick(opt, "options") or []))
    return values


def _model_ids_from(result):
    models = _pick(result, "models")
    ids = []
    if isinstance(models, dict):
        ids.extend(_ids_from_entries(
            _pick(models, "availableModels", "available_models", "models", "data")))
    elif isinstance(models, list):
        ids.extend(_ids_from_entries(models))
    ids.extend(_config_option_values(result, "model"))
    return _dedup(ids)


def _mode_ids_from(result):
    modes = _pick(result, "modes")
    ids = []
    if isinstance(modes, dict):
        ids.extend(_ids_from_entries(
            _pick(modes, "availableModes", "available_modes", "modes")))
    elif isinstance(modes, list):
        ids.extend(_ids_from_entries(modes))
    ids.extend(_config_option_values(result, "mode"))
    return _dedup(ids)


def _session_updates(messages):
    updates = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("method") == "session/update":
            params = msg.get("params") or {}
            update = params.get("update") if isinstance(params, dict) else None
            if isinstance(update, dict):
                updates.append(update)
    return updates


def _update_type(update):
    return _pick(update, "sessionUpdate", "session_update")


def _chunk_texts(updates, update_type):
    texts = []
    for update in updates:
        if _update_type(update) == update_type:
            texts.append(_flatten_content(_pick(update, "content")))
    return texts


def _stop_reason(result):
    return _pick(result, "stopReason", "stop_reason")


# ---------------------------------------------------------------------------
# Mock OpenAI-compatible server
# ---------------------------------------------------------------------------

def _chunk(delta, finish_reason=None, model=MOCK_MODEL):
    return {
        "id": "chatcmpl-voltasass-mock",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _tool_call_chunks():
    arg_fragments = [
        '{"path": "hello.txt", "target": "before", "rep',
        'lacement": "after"}',
    ]
    chunks = [
        _chunk({"role": "assistant", "content": "<think>Plan"}),
        _chunk({"content": "ning the edit."}),
        _chunk({"content": "</think>"}),
        _chunk({"content": "I'll update hello.txt, replacing 'before' with 'after'."}),
        _chunk({"tool_calls": [{
            "index": 0,
            "id": TOOL_CALL_ID,
            "type": "function",
            "function": {"name": "edit_file", "arguments": ""},
        }]}),
    ]
    for fragment in arg_fragments:
        chunks.append(_chunk({"tool_calls": [{
            "index": 0,
            "function": {"arguments": fragment},
        }]}))
    chunks.append(_chunk({}, finish_reason="tool_calls"))
    return chunks


def _final_chunks():
    return [
        _chunk({"role": "assistant", "content": "<think>Verified.</think>"}),
        _chunk({"content": "Done — hello.txt has been updated."}),
        _chunk({}, finish_reason="stop"),
    ]


def _script_mode(body):
    messages = body.get("messages") or []
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            if SLOW_MARKER in _flatten_content(message.get("content")):
                return "slow"
    if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
        return "final"
    return "tool_call"


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    server_version = "VoltaSASSMock/1.0"

    def log_message(self, fmt, *args):  # keep test output clean
        return

    def _send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except OSError:
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok", "ok": True})
        elif path in ("/v1/models", "/models"):
            self._send_json(200, {
                "object": "list",
                "data": [
                    {"id": MOCK_MODEL, "object": "model", "owned_by": "voltasass-test"},
                    {"id": "mock-model-small", "object": "model", "owned_by": "voltasass-test"},
                ],
            })
        else:
            self._send_json(404, {"error": {"message": "not found: %s" % path}})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        with self.server.chat_requests_lock:
            self.server.chat_requests.append(body)

        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": "not found: %s" % path}})
            return

        mode = _script_mode(body)
        if body.get("stream"):
            if mode == "slow":
                self._send_slow_sse()
            elif mode == "final":
                self._send_sse(_final_chunks())
            else:
                self._send_sse(_tool_call_chunks())
        else:
            self._send_completion(mode)

    def _send_sse(self, chunks):
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            for chunk in chunks:
                line = "data: %s\n\n" % json.dumps(chunk, ensure_ascii=False)
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_slow_sse(self):
        # ~12s of streamed chunks; a cancelled prompt must not wait for all.
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            prefix = [
                _chunk({"role": "assistant", "content": "<think>Streaming slowly.</think>"}),
                _chunk({"content": "Working on it tick"}),
            ]
            for chunk in prefix:
                self.wfile.write(
                    ("data: %s\n\n" % json.dumps(chunk, ensure_ascii=False)).encode("utf-8"))
                self.wfile.flush()
            for _ in range(60):
                time.sleep(0.2)
                line = "data: %s\n\n" % json.dumps(_chunk({"content": " tick"}), ensure_ascii=False)
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(
                ("data: %s\n\n" % json.dumps(_chunk({}, finish_reason="stop"), ensure_ascii=False)).encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_completion(self, mode):
        if mode == "tool_call":
            message = {
                "role": "assistant",
                "content": "<think>Planning the edit.</think>I'll update hello.txt, replacing 'before' with 'after'.",
                "tool_calls": [{
                    "id": TOOL_CALL_ID,
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps({
                            "path": "hello.txt",
                            "target": "before",
                            "replacement": "after",
                        }),
                    },
                }],
            }
            finish = "tool_calls"
        else:
            message = {
                "role": "assistant",
                "content": "<think>Verified.</think>Done — hello.txt has been updated.",
            }
            finish = "stop"
        self._send_json(200, {
            "id": "chatcmpl-voltasass-mock",
            "object": "chat.completion",
            "created": 1700000000,
            "model": MOCK_MODEL,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        })


def _start_mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    server.daemon_threads = True
    server.chat_requests = []
    server.chat_requests_lock = threading.Lock()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return server


# ---------------------------------------------------------------------------
# ACP client harness (real subprocess, NDJSON over stdio)
# ---------------------------------------------------------------------------

class _RpcError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__("RPC error %s: %s" % (code, message))
        self.code = code
        self.message = message
        self.data = data


class _AcpClient:
    """Minimal ACP client: JSON-RPC 2.0, one message per stdout line.

    A reader thread records every incoming message in arrival order and
    auto-answers agent->client requests (notably
    ``session/request_permission`` with ``allow_once``) so the test thread
    only has to await responses.
    """

    def __init__(self, argv, env, cwd):
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._cond = threading.Condition()
        self._messages = []
        self._responses = {}
        self._next_id = 1
        self._write_lock = threading.Lock()
        self._stderr_lines = []
        self._protocol_errors = []
        self.permission_requests = []
        self.last_request_id = None
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._stderr_reader = threading.Thread(target=self._stderr_loop, daemon=True)
        self._reader.start()
        self._stderr_reader.start()

    # -- transport ---------------------------------------------------------

    def _reader_loop(self):
        try:
            for line in self._proc.stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except ValueError:
                    with self._cond:
                        self._protocol_errors.append(stripped)
                        self._cond.notify_all()
                    continue
                is_request = (
                    isinstance(msg, dict) and "method" in msg and "id" in msg)
                with self._cond:
                    self._messages.append(msg)
                    if isinstance(msg, dict) and "method" not in msg and "id" in msg:
                        self._responses[msg["id"]] = msg
                    self._cond.notify_all()
                if is_request:
                    self._handle_client_request(msg)
        except (OSError, ValueError):
            pass
        finally:
            with self._cond:
                self._cond.notify_all()

    def _stderr_loop(self):
        try:
            for line in self._proc.stderr:
                self._stderr_lines.append(line)
        except (OSError, ValueError):
            pass

    def _handle_client_request(self, msg):
        method = msg.get("method")
        params = msg.get("params") or {}
        req_id = msg.get("id")
        if method == "session/request_permission":
            chosen = None
            options = params.get("options") or [] if isinstance(params, dict) else []
            for opt in options:
                if isinstance(opt, dict):
                    oid = _pick(opt, "optionId", "option_id", "id")
                    if oid == "allow_once":
                        chosen = oid
                        break
            if chosen is None:
                for opt in options:
                    if isinstance(opt, dict):
                        oid = _pick(opt, "optionId", "option_id", "id")
                        if oid and str(oid).startswith("allow"):
                            chosen = oid
                            break
            if chosen is None:
                chosen = "allow_once"
            self.permission_requests.append({"params": params, "optionId": chosen})
            self._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"outcome": {"outcome": "selected", "optionId": chosen}},
            })
        else:
            self._send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": "client method not supported by test harness: %s" % method,
                },
            })

    def _send(self, obj):
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with self._write_lock:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()

    # -- inspection ---------------------------------------------------------

    def stderr_tail(self, limit=4000):
        return "".join(self._stderr_lines)[-limit:]

    def protocol_errors(self):
        return list(self._protocol_errors)

    def log_length(self):
        with self._cond:
            return len(self._messages)

    def messages_since(self, start):
        with self._cond:
            return list(self._messages[start:])

    def all_messages(self):
        with self._cond:
            return list(self._messages)

    # -- waiting ------------------------------------------------------------

    def _wait(self, predicate, timeout, description):
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if predicate():
                    return
                returncode = self._proc.poll()
                if returncode is not None:
                    raise AssertionError(
                        "agent exited (code=%s) while waiting for %s\nstderr:\n%s"
                        % (returncode, description, self.stderr_tail()))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(
                        "timed out after %.1fs waiting for %s\nstderr:\n%s"
                        % (timeout, description, self.stderr_tail()))
                self._cond.wait(remaining)

    def wait_for_message(self, predicate, timeout, description):
        self._wait(lambda: predicate(list(self._messages)), timeout, description)

    # -- requests / notifications ------------------------------------------

    def send_request(self, method, params=None):
        with self._cond:
            req_id = self._next_id
            self._next_id += 1
            self.last_request_id = req_id
        self._send({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        })
        return req_id

    def wait_response(self, req_id, timeout=15.0):
        self._wait(lambda: req_id in self._responses, timeout,
                   "response to request id=%s" % req_id)
        msg = self._responses[req_id]
        error = msg.get("error")
        if error is not None:
            if isinstance(error, dict):
                raise _RpcError(error.get("code"), error.get("message"), error.get("data"))
            raise _RpcError(None, str(error))
        return msg.get("result")

    def request(self, method, params=None, timeout=15.0):
        req_id = self.send_request(method, params)
        return self.wait_response(req_id, timeout=timeout)

    def notify(self, method, params=None):
        self._send({
            "jsonrpc": "2.0",
            "method": method,
            "params": params or {},
        })

    def close(self):
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# Static launcher checks (no agent spawn, platform independent)
# ---------------------------------------------------------------------------

class TestLaunchersStatic(unittest.TestCase):
    def test_launcher_scripts_exist_and_never_write_stdout(self):
        cmd_path = os.path.join(SCRIPTS_DIR, "voltasass-acp.cmd")
        sh_path = os.path.join(SCRIPTS_DIR, "voltasass-acp.sh")
        self.assertTrue(os.path.isfile(cmd_path), "missing %s" % cmd_path)
        self.assertTrue(os.path.isfile(sh_path), "missing %s" % sh_path)

        with open(cmd_path, encoding="utf-8") as fh:
            cmd = fh.read()
        self.assertTrue(cmd.lstrip().lower().startswith("@echo off"))
        self.assertIn("setlocal", cmd)
        self.assertIn("%~dp0", cmd)
        self.assertIn("PYTHONUTF8=1", cmd)
        self.assertIn("VOLTASASS_PYTHON", cmd)
        self.assertIn("py -3", cmd)
        self.assertIn("-u", cmd)
        for line in cmd.splitlines():
            stripped = line.strip().lower()
            if stripped.startswith("echo "):
                self.assertIn(">&2", line,
                              ".cmd echo must go to stderr (ACP stdio purity): %r" % line)

        with open(sh_path, encoding="utf-8") as fh:
            sh = fh.read()
        self.assertTrue(sh.startswith("#!/usr/bin/env sh"))
        self.assertIn("set -eu", sh)
        self.assertIn("PYTHONUTF8=1", sh)
        self.assertIn("VOLTASASS_PYTHON", sh)
        self.assertIn("python3", sh)
        self.assertIn(">&2", sh)
        for line in sh.splitlines():
            stripped = line.strip()
            if stripped.startswith("echo "):
                self.assertIn(">&2", line,
                              ".sh echo must go to stderr (ACP stdio purity): %r" % line)


# ---------------------------------------------------------------------------
# Full ACP lifecycle over real stdio against the mock server
# ---------------------------------------------------------------------------

class TestVoltaSassAcpE2E(unittest.TestCase):
    _client = None
    _init_result = None
    _new_result = None
    _session_id = None
    _model_ids = []
    _mode_ids = []
    _prompt_done = False
    _prompt_result = None
    _prompt_updates = []

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="voltasass-acp-e2e-")
        base = cls._tmp.name
        cls.workspace = os.path.join(base, "ws")
        cls.state_dir = os.path.join(base, "state")
        cls.models_dir = os.path.join(base, "models")
        for path in (cls.workspace, cls.state_dir, cls.models_dir):
            os.makedirs(path, exist_ok=True)
        with open(os.path.join(cls.workspace, "hello.txt"), "w", encoding="utf-8") as fh:
            fh.write("before\n")

        cls.server = _start_mock_server()
        port = cls.server.server_address[1]

        env = dict(os.environ)
        env.pop("VOLTASASS_API_KEY", None)
        env.update({
            "VOLTASASS_URL": "http://127.0.0.1:%d" % port,
            "VOLTASASS_SKIP_AUTOSTART": "1",
            "VOLTASASS_STATE_DIR": cls.state_dir,
            "VOLTASASS_AUTO_APPROVE": "0",
            "VOLTASASS_MODELS_DIR": cls.models_dir,
            "VOLTASASS_MODEL": MOCK_MODEL,
            "VOLTASASS_ROOT": REPO_ROOT,
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
        })
        cls.client = _AcpClient(
            [sys.executable, "-u", AGENT_SCRIPT], env=env, cwd=REPO_ROOT)

    @classmethod
    def tearDownClass(cls):
        try:
            if cls._client is not None:
                cls._client.close()
        finally:
            try:
                cls.server.shutdown()
                cls.server.server_close()
            finally:
                cls._tmp.cleanup()

    def setUp(self):
        self._ensure_session()

    # -- shared lifecycle state ---------------------------------------------

    @classmethod
    def _ensure_session(cls):
        if cls._session_id:
            return
        if cls._init_result is None:
            cls._init_result = cls.client.request("initialize", {
                "protocolVersion": 1,
                "clientCapabilities": {
                    "fs": {"readTextFile": False, "writeTextFile": False},
                    "terminal": False,
                },
                "clientInfo": {
                    "name": "voltasass-e2e-test",
                    "title": "VoltaSASS E2E Test",
                    "version": "0.1.0",
                },
            }, timeout=20) or {}
        cls._new_result = cls.client.request("session/new", {
            "cwd": cls.workspace,
            "mcpServers": [],
        }, timeout=20) or {}
        cls._session_id = _pick(cls._new_result, "sessionId", "session_id", "id")
        if not cls._session_id:
            raise AssertionError(
                "session/new returned no sessionId: %r (stderr:\n%s)"
                % (cls._new_result, cls.client.stderr_tail()))
        cls._model_ids = _model_ids_from(cls._new_result)
        cls._mode_ids = _mode_ids_from(cls._new_result)

    @classmethod
    def _preferred_model(cls):
        if MOCK_MODEL in cls._model_ids:
            return MOCK_MODEL
        return cls._model_ids[0] if cls._model_ids else MOCK_MODEL

    @classmethod
    def _preferred_mode(cls):
        return cls._mode_ids[0] if cls._mode_ids else "default"

    @classmethod
    def _run_standard_prompt(cls):
        if cls._prompt_done:
            return cls._prompt_result, cls._prompt_updates
        mark = cls.client.log_length()
        hello_uri = "file://" + cls.workspace.replace(os.sep, "/") + "/hello.txt"
        result = cls.client.request("session/prompt", {
            "sessionId": cls._session_id,
            "prompt": [
                {
                    "type": "text",
                    "text": "Please edit hello.txt: replace 'before' with 'after'.",
                },
                {
                    "type": "resource",
                    "resource": {
                        "text": "embedded context: hello.txt currently contains the word before",
                        "uri": hello_uri,
                        "mimeType": "text/plain",
                    },
                },
            ],
        }, timeout=30) or {}
        cls._prompt_updates = _session_updates(cls.client.messages_since(mark))
        cls._prompt_result = result
        cls._prompt_done = True
        return result, cls._prompt_updates

    # -- 1. initialize --------------------------------------------------------

    def test_01_initialize(self):
        result = self._init_result
        self.assertIsInstance(result, dict)
        self.assertEqual(_pick(result, "protocolVersion", "protocol_version"), 1)

        agent_info = _pick(result, "agentInfo", "agent_info") or {}
        self.assertIsInstance(agent_info, dict)
        self.assertTrue(_pick(agent_info, "name"))
        self.assertIn("voltasass", str(_pick(agent_info, "name")).lower())

        caps = _pick(result, "agentCapabilities", "agent_capabilities") or {}
        self.assertIsInstance(caps, dict)
        self.assertTrue(_pick(caps, "loadSession", "load_session"),
                        "agentCapabilities.loadSession must be true")

        prompt_caps = (
            _pick(caps, "promptCapabilities", "prompt_capabilities")
            or _pick(result, "promptCapabilities", "prompt_capabilities")
            or {}
        )
        self.assertTrue(
            _pick(prompt_caps, "embeddedContext", "embedded_context"),
            "promptCapabilities.embeddedContext must be true")

        self.assertEqual(self.client.protocol_errors(), [],
                         "every stdout line must be a valid JSON-RPC message")

    # -- 2. session/new -------------------------------------------------------

    def test_02_new_session(self):
        result = self._new_result
        self.assertIsInstance(result, dict)
        self.assertTrue(_pick(result, "sessionId", "session_id"))
        self.assertEqual(_pick(result, "sessionId", "session_id"), self._session_id)

        config_options = _pick(result, "configOptions", "config_options")
        self.assertIsInstance(config_options, list)
        self.assertTrue(config_options, "configOptions must be non-empty")

        self.assertTrue(self._model_ids,
                        "session/new must expose models (models field or model config options)")
        self.assertTrue(self._mode_ids,
                        "session/new must expose modes (modes field or mode config options)")

    # -- 3. set model / mode / config option ----------------------------------

    def test_03_set_model_mode_and_config_option(self):
        model_id = self._preferred_model()
        mode_id = self._preferred_mode()
        session_id = self._session_id

        # session/set_mode (canonical ACP), falling back to the equivalent
        # session/set_config_option only if the method is not offered.
        try:
            self.client.request("session/set_mode", {
                "sessionId": session_id,
                "modeId": mode_id,
            }, timeout=15)
        except _RpcError as exc:
            if exc.code != -32601:
                raise
            self.client.request("session/set_config_option", {
                "sessionId": session_id,
                "configId": "mode",
                "value": mode_id,
            }, timeout=15)

        # session/set_model (extension alias); -32601 means this agent only
        # offers the canonical session/set_config_option, verified below.
        try:
            self.client.request("session/set_model", {
                "sessionId": session_id,
                "modelId": model_id,
            }, timeout=15)
        except _RpcError as exc:
            if exc.code != -32601:
                raise

        # session/set_config_option (canonical ACP).
        cfg_result = self.client.request("session/set_config_option", {
            "sessionId": session_id,
            "configId": "model",
            "value": model_id,
        }, timeout=15) or {}
        if isinstance(cfg_result, dict):
            returned = _pick(cfg_result, "configOptions", "config_options")
            if returned is not None:
                self.assertTrue(returned)

    # -- 4. session/prompt: streaming, tools, permission ----------------------

    def test_04_prompt_streaming_tools_and_permission(self):
        result, updates = self._run_standard_prompt()

        self.assertIsInstance(result, dict)
        self.assertEqual(_stop_reason(result), "end_turn")

        thought_text = "".join(_chunk_texts(updates, "agent_thought_chunk"))
        self.assertIn("Planning the edit", thought_text)

        message_text = "".join(_chunk_texts(updates, "agent_message_chunk"))
        self.assertTrue(message_text.strip(),
                        "expected at least one agent_message_chunk")

        tool_calls = [u for u in updates if _update_type(u) == "tool_call"]
        self.assertTrue(tool_calls, "expected a streamed tool_call update")
        tool_call = tool_calls[0]
        # ACP ToolCall has no non-standard `name` field; the title carries it.
        self.assertNotIn("name", tool_call)
        locations = _pick(tool_call, "locations") or []
        self.assertTrue(locations, "tool_call must carry locations")
        paths = [
            str(_pick(loc, "path", "file", "uri") or "")
            for loc in locations if isinstance(loc, dict)
        ]
        self.assertTrue(any(p.endswith("hello.txt") for p in paths),
                        "tool_call locations must reference hello.txt: %r" % (paths,))

        # Permission: AUTO_APPROVE=0, so the agent must have asked and the
        # harness must have answered allow_once.
        self.assertTrue(self.client.permission_requests,
                        "expected a session/request_permission request")
        self.assertTrue(
            any(p["optionId"] == "allow_once" for p in self.client.permission_requests),
            "test harness must respond allow_once to permission requests")

        tool_updates = [u for u in updates if _update_type(u) == "tool_call_update"]
        self.assertTrue(tool_updates, "expected a tool_call_update after tool execution")
        self.assertTrue(
            any("diff" in json.dumps(u, ensure_ascii=False) or _pick(u, "content")
                for u in tool_updates),
            "tool_call_update must carry a diff or content")

        with open(os.path.join(self.workspace, "hello.txt"), encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), "after")

        # The embedded resource block must reach the model as context.
        with self.server.chat_requests_lock:
            bodies = list(self.server.chat_requests)
        seen_text = "".join(
            _flatten_content(m.get("content"))
            for body in bodies
            for m in (body.get("messages") or [])
            if isinstance(m, dict)
        ).lower()
        self.assertIn("embedded context", seen_text)

    # -- 5. session/list --------------------------------------------------------

    def test_05_list_sessions(self):
        try:
            result = self.client.request(
                "session/list", {"cwd": self.workspace}, timeout=15)
        except _RpcError as exc:
            if exc.code != -32601:
                raise
            result = self.client.request(
                "unstable/listSessions", {"cwd": self.workspace}, timeout=15)

        if isinstance(result, list):
            sessions = result
        elif isinstance(result, dict):
            sessions = _pick(result, "sessions", "listSessions", "items") or []
        else:
            sessions = []
        ids = [_pick(s, "sessionId", "session_id", "id") for s in sessions
               if isinstance(s, dict)]
        self.assertIn(self._session_id, ids,
                      "session/list must include the current session; got %r" % (ids,))

    # -- 6. session/load replays history before responding --------------------

    def test_06_load_session_replays_history_before_response(self):
        if not self._prompt_done:
            self._run_standard_prompt()

        mark = self.client.log_length()
        self.client.request("session/load", {
            "sessionId": self._session_id,
            "cwd": self.workspace,
            "mcpServers": [],
        }, timeout=20)
        load_id = self.client.last_request_id
        messages = self.client.messages_since(mark)

        response_idx = len(messages)
        for idx, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("id") == load_id and "method" not in msg:
                response_idx = idx
                break

        replayed = _session_updates(messages[:response_idx])
        self.assertTrue(
            replayed,
            "session/load must replay session/update history BEFORE its response")
        replayed_types = {_update_type(u) for u in replayed}
        self.assertTrue(
            replayed_types & {"agent_thought_chunk", "agent_message_chunk",
                              "tool_call", "tool_call_update"},
            "replayed history must include prior chunks/tool calls; got %r"
            % (sorted(str(t) for t in replayed_types),))

    # -- 7. session/cancel during a slow stream ---------------------------------

    def test_07_cancel_slow_prompt(self):
        mark = self.client.log_length()
        req_id = self.client.send_request("session/prompt", {
            "sessionId": self._session_id,
            "prompt": [{
                "type": "text",
                "text": "Stream slowly please. %s" % SLOW_MARKER,
            }],
        })

        def _has_chunk(msgs):
            return any(
                _update_type(u) in ("agent_thought_chunk", "agent_message_chunk")
                for u in _session_updates(msgs[mark:])
            )

        try:
            self.client.wait_for_message(
                _has_chunk, timeout=5,
                description="first streamed chunk of the slow prompt")
        except AssertionError:
            # Even if the agent buffers chunks, cancel must still land while
            # the ~12s mock stream is in flight.
            pass

        self.client.notify("session/cancel", {"sessionId": self._session_id})
        try:
            result = self.client.wait_response(req_id, timeout=8) or {}
        except AssertionError as exc:
            self.fail("cancelled prompt did not terminate promptly: %s" % exc)
        self.assertEqual(_stop_reason(result), "cancelled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
