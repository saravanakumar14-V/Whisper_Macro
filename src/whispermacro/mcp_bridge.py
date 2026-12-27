"""Zero-dependency MCP JSON-RPC 2.0 stdio client for Tier-2 fallback recovery."""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_MCP_TIMEOUT = 30.0
_PROTOCOL_VERSION = "2024-11-05"
_PREFERRED_TOOL_TOKENS = ("run", "execute", "task", "act", "action", "command", "click")


class McpBridgeError(RuntimeError):
    """Raised on MCP startup, protocol, timeout, or secret-guard failures."""


def parse_mcp_command(command: str) -> list[str]:
    """Parse an MCP server command safely without shell=True, preserving Windows paths."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("MCP fallback command must be a non-empty string")
    tokens = shlex.split(command, posix=(os.name != "nt"))
    cleaned: list[str] = []
    for tok in tokens:
        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
            cleaned.append(tok[1:-1])
        else:
            cleaned.append(tok)
    if not cleaned:
        raise ValueError("MCP fallback command produced no executable tokens")
    return cleaned


class McpBridgeClient:
    """Minimal JSON-RPC 2.0 stdio client supporting Freefall MCP and similar servers.

    Uses ``subprocess.Popen`` with an explicit ``argv`` list (never ``shell=True``),
    drains ``stderr`` in a bounded background thread to avoid Windows pipe deadlocks,
    and ignores blank lines and server notifications while waiting for matching IDs.
    """

    def __init__(
        self,
        command: Sequence[str] | str,
        *,
        tool_name: str | None = None,
        timeout: float = DEFAULT_MCP_TIMEOUT,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.argv: list[str] = (
            parse_mcp_command(command) if isinstance(command, str) else [str(x) for x in command]
        )
        if not self.argv:
            raise ValueError("MCP command argv must be non-empty")
        self.tool_name = tool_name
        self.timeout = timeout
        self.env = dict(env) if env is not None else None

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._next_id = 1
        self._initialized = False
        self._selected_tool: str | None = None
        self._tools_cache: list[dict[str, Any]] = []

    def _drain_stdout(self, stream: Any) -> None:
        try:
            for line in stream:
                self._stdout_queue.put(line)
        except Exception:
            pass
        finally:
            self._stdout_queue.put(None)

    def _drain_stderr(self, stream: Any) -> None:
        try:
            for line in stream:
                self._stderr_lines.append(line.rstrip())
        except Exception:
            pass

    def _stderr_summary(self) -> str:
        if not self._stderr_lines:
            return ""
        tail = " | ".join(list(self._stderr_lines)[-5:])
        return f" (stderr: {tail})"

    def start(self) -> None:
        """Spawn the MCP server subprocess and perform the initialize handshake."""
        if self._proc is not None and self._initialized:
            return
        try:
            proc = subprocess.Popen(
                self.argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                shell=False,
                env=self.env,
            )
        except OSError as exc:
            raise McpBridgeError(f"Failed to spawn MCP server {self.argv!r}: {exc}") from exc

        self._proc = proc
        self._stdout_queue = queue.Queue()
        self._stderr_lines.clear()
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, args=(proc.stdout,), name="wm-mcp-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(proc.stderr,), name="wm-mcp-stderr", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "whispermacro", "version": "0.1.0"},
                },
            )
            self._notify("notifications/initialized", {})
            self._initialized = True
        except Exception:
            self.close()
            raise

    def _write_json(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise McpBridgeError("MCP server process is not running")
        try:
            self._proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise McpBridgeError(
                f"Failed writing to MCP server{self._stderr_summary()}: {exc}"
            ) from exc

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._write_json(payload)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._write_json(payload)

        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise McpBridgeError(
                    f"MCP request '{method}' timed out after {self.timeout:.1f}s{self._stderr_summary()}"
                )
            try:
                line = self._stdout_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise McpBridgeError(
                    f"MCP request '{method}' timed out after {self.timeout:.1f}s{self._stderr_summary()}"
                ) from exc

            if line is None:
                raise McpBridgeError(
                    f"MCP server closed stdout unexpectedly during '{method}'{self._stderr_summary()}"
                )
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            # Ignore server notifications or responses for other IDs.
            if msg.get("id") != req_id:
                continue
            if "error" in msg and msg["error"] is not None:
                raise McpBridgeError(f"MCP error during '{method}': {msg['error']}")
            result = msg.get("result")
            return result if isinstance(result, dict) else {"value": result}

    def list_tools(self) -> list[dict[str, Any]]:
        """Call `tools/list` on the MCP server."""
        self.start()
        result = self._request("tools/list", {})
        tools = result.get("tools", [])
        self._tools_cache = [t for t in tools if isinstance(t, dict)]
        return list(self._tools_cache)

    def _select_tool(self) -> str:
        if self.tool_name:
            return self.tool_name
        if self._selected_tool:
            return self._selected_tool
        tools = self._tools_cache or self.list_tools()
        if not tools:
            raise McpBridgeError("MCP server exposed no tools in tools/list")
        for token in _PREFERRED_TOOL_TOKENS:
            for tool in tools:
                name = str(tool.get("name", ""))
                if token in name.lower():
                    self._selected_tool = name
                    return name
        first_name = str(tools[0].get("name", "")).strip()
        if not first_name:
            raise McpBridgeError("MCP server returned a tool with an empty name")
        self._selected_tool = first_name
        return first_name

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call `tools/call` for the given tool name and arguments."""
        self.start()
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError") is True:
            raise McpBridgeError(f"MCP tool '{name}' returned error: {result}")
        return result

    def run_fallback_step(
        self,
        *,
        action_kind: str,
        intent: str,
        old_selector: str,
        step_id: str,
        url: str = "",
        value: str | None = None,
        is_secret: bool = False,
    ) -> dict[str, Any]:
        """Execute a single non-secret Tier-2 fallback step via MCP.

        SECURITY: Fails closed whenever ``is_secret=True`` so secret values are
        never sent to an external MCP server.
        """
        if is_secret:
            raise McpBridgeError(
                f"Refusing to send secret step '{step_id or action_kind}' to MCP fallback."
            )
        self.start()
        tool = self._select_tool()
        arguments: dict[str, Any] = {
            "action_kind": action_kind,
            "intent": intent,
            "old_selector": old_selector,
            "step_id": step_id,
            "url": url,
        }
        if value is not None:
            arguments["value"] = value
        return self.call_tool(tool, arguments)

    def close(self) -> None:
        """Terminate the MCP subprocess cleanly."""
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def __enter__(self) -> McpBridgeClient:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
