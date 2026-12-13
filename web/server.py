#!/usr/bin/env python3
"""Local web control surface for the MRT3 live accompaniment CLI.

The server is a thin, dependency-free wrapper around ``dist/mrt3-linux-sm86/mrt3``.
It never imports the Rust code and it does not start the model until the browser
asks it to.  The CLI owns audio, GPU state and prompt changes; this process only
builds a validated argument vector, forwards a small set of stdin commands and
reports the CLI's output.

Design constraints:

* stdlib only, so the web UI runs on the same workstation without a package
  install;
* no shell.  Arguments are passed as a list, never interpolated into a command
  string;
* the HTTP surface is deliberately small: status, devices, start, command and
  stop, plus static files from ``web/``;
* the listener binds loopback unless ``--host`` names a LAN address;
* POST requests must be JSON and are checked against ``Origin``,
  ``Sec-Fetch-Site`` and ``Host`` so a random page on the LAN cannot drive the
  audio engine;
* stopping is graceful: ``q`` is written to stdin, then the process is given
  time to finish before SIGTERM/SIGKILL are used.

Run::

    python3 web/server.py --host 192.168.1.189 --port 8080

Then open ``http://192.168.1.189:8080/``.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import mimetypes
import os
import posixpath
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Constants and paths
# ---------------------------------------------------------------------------

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
DEFAULT_CLI = PROJECT_ROOT / "dist" / "mrt3-linux-sm86" / "mrt3"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080

ROLES = (
    "bass",
    "drums",
    "other",
    "bass+drums",
    "bass+other",
    "drums+other",
    "bass+drums+other",
)

DEFAULT_PROMPT = "warm upright bass"
DEFAULT_ROLE = "bass"
OFFSET_MIN = -200
OFFSET_MAX = 400
OFFSET_STEP = 5

MAX_PROMPT_LEN = 200
MAX_DEVICE_LEN = 128
MAX_BODY_BYTES = 16 * 1024
LOG_LIMIT = 400
DEVICE_CACHE_SECONDS = 15.0

LOG_PREFIX_RE = re.compile(r"^(role|offset_ms)=(.*)$")
RUNNING_RE = re.compile(r"^running\b", re.IGNORECASE)

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".map": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".wav": "audio/wav",
    ".webmanifest": "application/manifest+json",
}

SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    (
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "media-src 'self' blob:; "
        "connect-src 'self'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    ),
)


# ---------------------------------------------------------------------------
# Errors used to map cleanly onto HTTP responses
# ---------------------------------------------------------------------------


class ValidationError(ValueError):
    """The caller supplied an invalid field or command."""


class ConflictError(RuntimeError):
    """The requested transition is not valid in the current state."""


class HTTPError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def clean_text(value: Any, field: str, *, max_length: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string")
    text = value.strip()
    if not text and not allow_empty:
        raise ValidationError(f"{field} must not be empty")
    if len(text) > max_length:
        raise ValidationError(f"{field} must be at most {max_length} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise ValidationError(f"{field} must not contain control characters")
    return text


def clean_device(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError(f"{field} must be a string or null")
    text = value.strip()
    if not text:
        return None
    if len(text) > MAX_DEVICE_LEN:
        raise ValidationError(f"{field} must be at most {MAX_DEVICE_LEN} characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise ValidationError(f"{field} must not contain control characters")
    return text


def clean_role(value: Any) -> str:
    text = clean_text(value, "role", max_length=32).lower()
    if text not in ROLES:
        raise ValidationError("role must be one of: " + ", ".join(ROLES))
    return text


def clean_prompt(value: Any) -> str:
    return clean_text(value, "prompt", max_length=MAX_PROMPT_LEN)


def clean_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{field} must be true or false")
    return value


def clean_int(value: Any, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{field} must be an integer")
    if not minimum <= value <= maximum:
        raise ValidationError(f"{field} must be between {minimum} and {maximum}")
    return value


def clean_mix(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("dry_wet must be a number")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValidationError("dry_wet must be between 0 and 1")
    return number


def quantize_offset(value: int) -> int:
    """The CLI adjusts live offset in 5 ms steps; snap a target to that grid."""

    return int(math.floor(value / OFFSET_STEP + 0.5)) * OFFSET_STEP


def build_settings(payload: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Validate a start payload and merge it over the current settings."""

    unknown = set(payload) - {
        "prompt",
        "role",
        "input_device",
        "output_device",
        "mono",
        "dry_wet",
        "offset_ms",
    }
    if unknown:
        raise ValidationError("unknown field(s): " + ", ".join(sorted(unknown)))

    settings = dict(base)
    if "prompt" in payload:
        settings["prompt"] = clean_prompt(payload["prompt"])
    if "role" in payload:
        settings["role"] = clean_role(payload["role"])
    if "input_device" in payload:
        settings["input_device"] = clean_device(payload["input_device"], "input_device")
    if "output_device" in payload:
        settings["output_device"] = clean_device(payload["output_device"], "output_device")
    if "mono" in payload:
        settings["mono"] = clean_bool(payload["mono"], "mono")
    if "dry_wet" in payload:
        settings["dry_wet"] = clean_mix(payload["dry_wet"])
    if "offset_ms" in payload:
        settings["offset_ms"] = clean_int(payload["offset_ms"], "offset_ms", OFFSET_MIN, OFFSET_MAX)
    return settings


class _Run:
    """One CLI process and the threads that watch it."""

    __slots__ = ("proc", "readers", "watcher", "stopping")

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self.readers: list[threading.Thread] = []
        self.watcher: threading.Thread | None = None
        self.stopping = False


# ---------------------------------------------------------------------------
# Engine session
# ---------------------------------------------------------------------------


class Mrt3Session:
    """Owns the optional MRT3 child process, its logs and its settings."""

    def __init__(
        self,
        cli: str | Path = DEFAULT_CLI,
        *,
        cwd: str | Path = PROJECT_ROOT,
        web_root: str | Path = WEB_DIR,
        stop_timeout: float = 8.0,
        device_timeout: float = 20.0,
    ) -> None:
        self.cli = Path(cli)
        self.cwd = Path(cwd)
        self.web_root = Path(web_root)
        self.stop_timeout = max(0.1, float(stop_timeout))
        self.device_timeout = max(0.1, float(device_timeout))

        self._lock = threading.RLock()
        self._stdin_lock = threading.Lock()
        self._logs: deque[dict[str, str]] = deque(maxlen=LOG_LIMIT)
        self._state = "stopped"
        self._settings: dict[str, Any] = {
            "prompt": DEFAULT_PROMPT,
            "role": DEFAULT_ROLE,
            "input_device": None,
            "output_device": None,
            "mono": False,
            "dry_wet": 1.0,
            "offset_ms": 0,
        }
        self._run: _Run | None = None
        self._devices: dict[str, Any] | None = None
        self._devices_at = 0.0

    # -- logging ---------------------------------------------------------

    def _log_locked(self, stream: str, text: str) -> None:
        self._logs.append(
            {"time": time.strftime("%H:%M:%S"), "stream": stream, "text": text}
        )

    def log(self, text: str, stream: str = "system") -> None:
        with self._lock:
            self._log_locked(stream, text)

    # -- status ----------------------------------------------------------

    def _status_locked(self) -> dict[str, Any]:
        logs = [entry["text"] for entry in self._logs]
        entries = [dict(entry) for entry in self._logs]
        run = self._run
        return {
            "state": self._state,
            "logs": logs,
            "log_entries": entries,
            "settings": dict(self._settings),
            "pid": run.proc.pid if run is not None else None,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    # -- device discovery ------------------------------------------------

    def devices(self, *, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if (
                not refresh
                and self._devices is not None
                and time.monotonic() - self._devices_at < DEVICE_CACHE_SECONDS
            ):
                return {
                    "inputs": list(self._devices["inputs"]),
                    "outputs": list(self._devices["outputs"]),
                    "error": self._devices["error"],
                }

        result = self._probe_devices()
        with self._lock:
            self._devices = result
            self._devices_at = time.monotonic()
        return {
            "inputs": list(result["inputs"]),
            "outputs": list(result["outputs"]),
            "error": result["error"],
        }

    def _probe_devices(self) -> dict[str, Any]:
        inputs: list[str] = []
        outputs: list[str] = []
        error: str | None = None
        try:
            completed = subprocess.run(
                [str(self.cli), "--list-devices"],
                cwd=str(self.cwd),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.device_timeout,
                check=False,
            )
            for line in completed.stdout.splitlines():
                line = line.rstrip()
                if line.startswith("in "):
                    name = line[3:].strip()
                    if name and name not in inputs:
                        inputs.append(name)
                elif line.startswith("out "):
                    name = line[4:].strip()
                    if name and name not in outputs:
                        outputs.append(name)
            if completed.returncode != 0:
                error = (completed.stderr.strip() or f"exit status {completed.returncode}")
        except (OSError, subprocess.SubprocessError) as exc:
            error = str(exc)
        return {"inputs": inputs, "outputs": outputs, "error": error}

    # -- process lifecycle ----------------------------------------------

    def _build_command(self, settings: dict[str, Any]) -> list[str]:
        cmd = [
            str(self.cli),
            "--live",
            "--prompt",
            settings["prompt"],
            "--role",
            settings["role"],
            "--dry-wet",
            f"{settings['dry_wet']:g}",
            "--offset-ms",
            str(settings["offset_ms"]),
        ]
        if settings["input_device"]:
            cmd += ["--input-device", settings["input_device"]]
        if settings["output_device"]:
            cmd += ["--output-device", settings["output_device"]]
        if settings["mono"]:
            cmd.append("--mono")
        return cmd

    def start(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = payload or {}
        if not isinstance(payload, dict):
            raise ValidationError("request body must be a JSON object")

        with self._lock:
            if self._state in ("starting", "running", "stopping"):
                raise ConflictError(f"cannot start while {self._state}")
            settings = build_settings(payload, self._settings)
            command = self._build_command(settings)

            self._logs.clear()
            self._state = "starting"
            self._settings = settings
            self._log_locked(
                "system",
                "starting: role={} prompt={!r} dry_wet={} offset_ms={}".format(
                    settings["role"],
                    settings["prompt"],
                    settings["dry_wet"],
                    settings["offset_ms"],
                ),
            )

            env = os.environ.copy()
            if hasattr(self, 'gate_db'):
                env['MRT3_GATE_DB'] = str(getattr(self, 'gate_db'))
            env.setdefault("PYTHONUNBUFFERED", "1")
            try:
                proc = subprocess.Popen(
                    command,
                    cwd=str(self.cwd),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                    close_fds=True,
                    env=env,
                    shell=False,
                )
            except OSError as exc:
                self._state = "error"
                self._log_locked("system", f"failed to launch MRT3: {exc}")
                raise RuntimeError(f"failed to launch MRT3: {exc}") from exc

            run = _Run(proc)
            self._run = run
            self._log_locked("system", f"process pid={proc.pid}")

            assert proc.stdout is not None and proc.stderr is not None
            for stream, name in ((proc.stdout, "stdout"), (proc.stderr, "stderr")):
                thread = threading.Thread(
                    target=self._read_stream,
                    args=(run, stream, name),
                    name=f"mrt3-{name}",
                    daemon=True,
                )
                run.readers.append(thread)
                thread.start()

            run.watcher = threading.Thread(
                target=self._watch, args=(run,), name="mrt3-watch", daemon=True
            )
            run.watcher.start()
            return self._status_locked()

    def _read_stream(self, run: _Run, stream: Any, name: str) -> None:
        try:
            for line in stream:
                text = line.rstrip("\r\n")
                if not text:
                    continue
                with self._lock:
                    if self._run is not run:
                        continue
                    if not text.startswith("input_db="):
                        self._log_locked(name, text)
                    self._observe_locked(text)
        except (OSError, ValueError):
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def _observe_locked(self, text: str) -> None:
        if RUNNING_RE.match(text.strip()):
            if self._state == "starting":
                self._state = "running"
                self._log_locked("system", "state=running")
            return

        match = LOG_PREFIX_RE.match(text)
        if not match:
            return
        key, value = match.group(1), match.group(2).strip()
        if key == "role" and value in ROLES:
            self._settings["role"] = value
        elif key == "offset_ms":
            try:
                self._settings["offset_ms"] = int(value)
            except ValueError:
                pass

    def _watch(self, run: _Run) -> None:
        returncode = run.proc.wait()
        # Let the readers drain the final lines before deciding the state.
        for thread in run.readers:
            thread.join(timeout=2.0)
        for pipe in (run.proc.stdin, run.proc.stdout, run.proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        with self._lock:
            if self._run is not run:
                return
            self._run = None
            if returncode == 0 or run.stopping:
                self._state = "stopped"
            else:
                self._state = "error"
            self._log_locked(
                "system", f"process exited status={returncode} state={self._state}"
            )

    def _signal_run(self, run: _Run, sig: int) -> None:
        try:
            os.killpg(os.getpgid(run.proc.pid), sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            run.proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass

    def stop(self) -> dict[str, Any]:
        with self._lock:
            run = self._run
            if run is None:
                if self._state != "stopped":
                    self._state = "stopped"
                return self._status_locked()
            first_stop = not run.stopping
            run.stopping = True
            self._state = "stopping"
            if first_stop:
                self._log_locked("system", "stopping: sending q")

        try:
            if run.proc.stdin is not None and run.proc.poll() is None:
                with self._stdin_lock:
                    run.proc.stdin.write("q\n")
                    run.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass

        try:
            run.proc.wait(timeout=self.stop_timeout)
        except subprocess.TimeoutExpired:
            self.log(f"no exit after {self.stop_timeout:g}s; terminating")
            self._signal_run(run, signal.SIGTERM)
            try:
                run.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.log("still alive; killing process group")
                self._signal_run(run, signal.SIGKILL)
                try:
                    run.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.log("process did not reap after SIGKILL")

        if run.watcher is not None:
            run.watcher.join(timeout=4.0)
        with self._lock:
            if self._run is run:
                self._run = None
                self._state = "stopped"
            return self._status_locked()

    # -- runtime commands ------------------------------------------------

    def _write_lines(self, run: _Run, lines: Iterable[str]) -> None:
        with self._stdin_lock:
            if self._run is not run or run.proc.poll() is not None:
                raise ConflictError("MRT3 process is not running")
            stdin = run.proc.stdin
            if stdin is None:
                raise ConflictError("MRT3 process has no stdin")
            try:
                for line in lines:
                    stdin.write(line + "\n")
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                raise ConflictError("MRT3 process is not accepting commands") from exc

    def command(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValidationError("request body must be a JSON object")
        unknown = set(payload) - {"command", "value"}
        if unknown:
            raise ValidationError("unknown field(s): " + ", ".join(sorted(unknown)))

        raw_command = payload.get("command")
        if not isinstance(raw_command, str) or not raw_command.strip():
            raise ValidationError("command must be a non-empty string")
        command = raw_command.strip().lower()
        value = payload.get("value")

        if command in ("q", "quit"):
            return self.stop()

        with self._lock:
            if self._state != "running":
                raise ConflictError(f"cannot send command while {self._state}")
            run = self._run
            if run is None:
                raise ConflictError("MRT3 process is not running")

            lines: list[str] = []
            display = command
            offset = self._settings["offset_ms"]

            if command == "role":
                role = clean_role(value)
                self._settings["role"] = role
                lines = ["role " + role]
                display = "role " + role
            elif command == "prompt":
                prompt = clean_prompt(value)
                self._settings["prompt"] = prompt
                lines = ["prompt " + prompt]
                display = "prompt " + prompt
            elif command in ("+", "-", "up", "down"):
                delta = OFFSET_STEP if command in ("+", "up") else -OFFSET_STEP
                lines = self._offset_lines(offset, delta)
                display = f"offset {delta:+d} ms"
            elif command == "offset":
                if isinstance(value, str) and value.strip() in ("+", "-"):
                    delta = OFFSET_STEP if value.strip() == "+" else -OFFSET_STEP
                    lines = self._offset_lines(offset, delta)
                    display = f"offset {delta:+d} ms"
                elif isinstance(value, bool) or not isinstance(value, int):
                    raise ValidationError("offset value must be an integer, '+' or '-'")
                else:
                    if not OFFSET_MIN <= value <= OFFSET_MAX:
                        raise ValidationError(
                            f"offset value must be between {OFFSET_MIN} and {OFFSET_MAX}"
                        )
                    target = quantize_offset(value)
                    lines = self._offset_lines(offset, target - offset)
                    display = f"offset -> {target} ms"
            elif command == "adjust":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValidationError("adjust value must be an integer")
                if abs(value) > OFFSET_MAX - OFFSET_MIN:
                    raise ValidationError("adjust value is too large")
                target = max(OFFSET_MIN, min(OFFSET_MAX, offset + value))
                target = quantize_offset(target)
                lines = self._offset_lines(offset, target - offset)
                display = f"offset {value:+d} ms"
            else:
                raise ValidationError(
                    "command must be one of: role, prompt, offset, adjust, +, -, q"
                )

            self._log_locked("system", ">> " + display)

        self._write_lines(run, lines)
        return self.status()

    def _offset_lines(self, current: int, delta: int) -> list[str]:
        if delta == 0:
            return []
        step = OFFSET_STEP if delta > 0 else -OFFSET_STEP
        remaining = abs(delta)
        if remaining % OFFSET_STEP:
            remaining = max(OFFSET_STEP, quantize_offset(remaining))
        count = remaining // OFFSET_STEP
        target = max(OFFSET_MIN, min(OFFSET_MAX, current + step * count))
        self._settings["offset_ms"] = target
        return ["+" if step > 0 else "-"] * count


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "MRT3Web/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # BaseHTTPRequestHandler writes access logs to stderr; keep the terminal
    # for the CLI log and silence per-request noise unless main() enables it.
    def log_message(self, format: str, *args: Any) -> None:
        if getattr(self.server, "verbose", False):
            super().log_message(format, *args)

    # -- small response helpers -----------------------------------------

    def _send_body(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if self.close_connection:
            self.send_header("Connection", "close")
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_body(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _html_error(self, status: int, message: str) -> None:
        body = (
            "<!doctype html><meta charset=utf-8><title>MRT3</title>"
            f"<h1>{status}</h1><p>{message}</p>"
        ).encode("utf-8")
        self._send_body(status, body, "text/html; charset=utf-8")

    # -- request guards --------------------------------------------------

    def _app(self) -> Mrt3Session:
        return self.server.app  # type: ignore[attr-defined]

    def _host_ok(self) -> bool:
        host_header = self.headers.get("Host")
        if not host_header:
            self._error(400, "missing Host header")
            return False
        hostname = host_header
        if hostname.startswith("["):  # IPv6 literal, not used but harmless
            hostname = hostname.split("]", 1)[0].lstrip("[")
        elif ":" in hostname:
            hostname = hostname.rsplit(":", 1)[0]
        hostname = hostname.strip().lower()
        bind_host = self.server.bind_host  # type: ignore[attr-defined]
        allowed = getattr(self.server, "allowed_hosts", set())
        if bind_host == "0.0.0.0":
            return True
        if hostname in allowed:
            return True
        self.close_connection = True
        self._error(403, "unrecognized Host header")
        return False

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if site == "cross-site":
            self.close_connection = True
            self._error(403, "cross-site request rejected")
            return False
        if origin is None:
            # Command-line clients do not send Origin; browsers always do for
            # cross-origin POSTs.  The Content-Type check still applies.
            return True
        if origin.strip().lower() == "null":
            self.close_connection = True
            self._error(403, "null Origin rejected")
            return False
        parsed = urllib.parse.urlsplit(origin)
        host_header = (self.headers.get("Host") or "").strip().lower()
        if parsed.scheme != "http" or parsed.netloc.lower() != host_header:
            self.close_connection = True
            self._error(403, "Origin does not match Host")
            return False
        return True

    def _read_json(self) -> dict[str, Any]:
        content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self.close_connection = True
            raise HTTPError(415, "Content-Type must be application/json")
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            self.close_connection = True
            raise HTTPError(411, "Content-Length is required")
        try:
            length = int(length_header)
        except ValueError as exc:
            self.close_connection = True
            raise HTTPError(400, "invalid Content-Length") from exc
        if length < 0:
            self.close_connection = True
            raise HTTPError(400, "invalid Content-Length")
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            raise HTTPError(413, f"request body exceeds {MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise HTTPError(400, "incomplete request body")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPError(400, "request body must be valid UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPError(400, "request body must be a JSON object")
        return payload

    # -- routing ---------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        if not self._host_ok():
            return
        parts = urllib.parse.urlsplit(self.path)
        path = parts.path
        app = self._app()

        if path == "/api/status":
            self._json(200, app.status())
            return
        if path == "/api/devices":
            query = urllib.parse.parse_qs(parts.query)
            refresh = query.get("refresh", ["0"])[0] in ("1", "true", "yes")
            self._json(200, app.devices(refresh=refresh))
            return
        if path == "/api/health":
            self._json(200, {"ok": True})
            return
        if path.startswith("/api/"):
            self._error(404, "unknown API endpoint")
            return
        self._serve_static(path)

    def do_HEAD(self) -> None:  # noqa: N802
        if not self._host_ok():
            return
        parts = urllib.parse.urlsplit(self.path)
        if parts.path.startswith("/api/"):
            if parts.path == "/api/status":
                self._json(200, self._app().status())
            elif parts.path == "/api/devices":
                self._json(200, self._app().devices())
            elif parts.path == "/api/health":
                self._json(200, {"ok": True})
            else:
                self._error(404, "unknown API endpoint")
            return
        self._serve_static(parts.path)

    def do_POST(self) -> None:  # noqa: N802
        if not self._host_ok():
            return
        if not self._origin_ok():
            return
        path = urllib.parse.urlsplit(self.path).path
        app = self._app()
        try:
            if path == "/api/start":
                self._json(200, app.start(self._read_json()))
            elif path == "/api/command":
                self._json(200, app.command(self._read_json()))
            elif path == "/api/stop":
                # Accept an empty body; consume it when present so keep-alive
                # connections stay in sync.
                length_header = self.headers.get("Content-Length")
                if length_header:
                    try:
                        length = int(length_header)
                    except ValueError as exc:
                        raise HTTPError(400, "invalid Content-Length") from exc
                    if length < 0 or length > MAX_BODY_BYTES:
                        raise HTTPError(400, "invalid Content-Length")
                    if length:
                        self.rfile.read(length)
                self._json(200, app.stop())
            elif path.startswith("/api/"):
                self.close_connection = True
                self._error(404, "unknown API endpoint")
            else:
                self.close_connection = True
                self._error(404, "not found")
        except HTTPError as exc:
            self._error(exc.status, exc.message)
        except ValidationError as exc:
            self._error(400, str(exc))
        except ConflictError as exc:
            self._error(409, str(exc))
        except RuntimeError as exc:
            self._error(500, str(exc))
        except Exception as exc:  # defensive: never leak a traceback
            app.log(f"internal error: {exc!r}", stream="stderr")
            self._error(500, "internal server error")

    # -- static files ----------------------------------------------------

    def _serve_static(self, url_path: str) -> None:
        app = self._app()
        try:
            decoded = urllib.parse.unquote(url_path, errors="strict")
        except UnicodeDecodeError:
            self._html_error(400, "invalid URL encoding")
            return
        if "\x00" in decoded:
            self._html_error(400, "invalid path")
            return

        relative = decoded.lstrip("/")
        if not relative or relative.endswith("/"):
            relative += "index.html"
        normalized = posixpath.normpath(relative)
        if normalized in (".", "..") or normalized.startswith("../") or normalized.startswith("/"):
            self._html_error(404, "not found")
            return

        root = app.web_root.resolve()
        target = (root / normalized).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            self._html_error(404, "not found")
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            if normalized == "index.html":
                self._html_error(
                    404, "web UI not installed: expected index.html next to server.py"
                )
            else:
                self._html_error(404, "not found")
            return

        try:
            body = target.read_bytes()
        except OSError:
            self._html_error(500, "cannot read file")
            return
        suffix = target.suffix.lower()
        content_type = MIME_TYPES.get(suffix)
        if content_type is None:
            guessed, _ = mimetypes.guess_type(str(target))
            content_type = guessed or "application/octet-stream"
        self._send_body(200, body, content_type)


class Mrt3HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: Mrt3Session) -> None:
        self.app = app
        self.bind_host = address[0]
        self.allowed_hosts = {
            address[0].lower(),
            "localhost",
            "127.0.0.1",
        }
        self.verbose = False
        super().__init__(address, RequestHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a local web UI for the MRT3 live accompaniment CLI.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=(
            "IPv4 address to bind (default: 127.0.0.1; use 192.168.1.189 for LAN access)"
        ),
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default: 8080)")
    parser.add_argument(
        "--cli",
        default=str(DEFAULT_CLI),
        help="path to the packaged mrt3 launcher",
    )
    parser.add_argument(
        "--web-root",
        default=str(WEB_DIR),
        help="directory containing index.html, CSS and JS",
    )
    parser.add_argument(
        "--stop-timeout",
        type=float,
        default=8.0,
        help="seconds to wait for a graceful exit after sending q (default: 8)",
    )
    parser.add_argument("--verbose", action="store_true", help="log every HTTP request")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)

    args.host = args.host.strip()
    try:
        if args.host.lower() == "localhost":
            args.host = "127.0.0.1"
        else:
            ipaddress.IPv4Address(args.host)
    except ipaddress.AddressValueError:
        parser.error("--host must be an IPv4 address, for example 192.168.1.189")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if args.stop_timeout <= 0:
        parser.error("--stop-timeout must be positive")

    args.cli = str(Path(args.cli).expanduser().resolve())
    args.web_root = str(Path(args.web_root).expanduser().resolve())
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cli = Path(args.cli)
    if not cli.exists():
        print(f"warning: MRT3 launcher not found: {cli}", file=sys.stderr)
    elif not os.access(cli, os.X_OK):
        print(f"warning: MRT3 launcher is not executable: {cli}", file=sys.stderr)

    web_root = Path(args.web_root)
    if not web_root.is_dir():
        print(f"warning: web root not found: {web_root}", file=sys.stderr)

    session = Mrt3Session(
        cli=cli,
        cwd=PROJECT_ROOT,
        web_root=web_root,
        stop_timeout=args.stop_timeout,
    )
    try:
        server = Mrt3HTTPServer((args.host, args.port), session)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    server.verbose = args.verbose
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    session.log(f"server listening on {url}")

    stopping = threading.Event()

    def shutdown(signum: int, _frame: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        session.log(f"received signal {signum}; shutting down")
        # shutdown() blocks until serve_forever() returns, so call it from a
        # helper thread rather than from the signal handler itself.
        threading.Thread(target=server.shutdown, name="mrt3-shutdown", daemon=True).start()

    try:
        signal.signal(signal.SIGINT, shutdown)
        signal.signal(signal.SIGTERM, shutdown)
    except ValueError:
        # main() may be called from a test thread; only the main thread can
        # install signal handlers.
        pass
    print(f"MRT3 web UI: {url}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        session.stop()
        server.server_close()
        print("MRT3 web server stopped", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
