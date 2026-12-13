#!/usr/bin/env python3
"""Tests for the MRT3 web server using a fake CLI (no GPU, no audio device).

Run from the project root::

    python3 -m unittest discover -s web -p 'test_*.py' -v

The fake CLI is a tiny Python script generated in a temporary directory.  It
mimics the stdout/stderr contract of the real launcher: ``--list-devices``,
``Running.`` on stderr, ``role=`` / ``offset_ms=`` / ``style updated`` echoes,
and ``q`` on stdin.  It also records every invocation and stdin line so the
tests can assert what the server actually did.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import server  # noqa: E402


# ---------------------------------------------------------------------------
# Fake CLI
# ---------------------------------------------------------------------------

FAKE_TEMPLATE = '''#!/usr/bin/env python3
"""Generated fake MRT3 launcher for tests."""
import json
import sys
import time
from pathlib import Path

MODE = {mode!r}
LOG = Path({log!r})


def record(**fields):
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(fields, sort_keys=True) + "\\n")


def main():
    argv = sys.argv[1:]
    record(event="invoke", argv=argv)
    if "--list-devices" in argv:
        print("in  Mic A")
        print("in  Mic B")
        print("out Speakers")
        print("out Headphones")
        return 0
    if MODE == "fail":
        sys.stderr.write("model load failed\\n")
        sys.stderr.flush()
        return 3

    sys.stderr.write("Loading model...\\n")
    sys.stderr.flush()
    time.sleep(0.02)
    sys.stderr.write(
        "Running. Commands with Enter: + / - (5 ms), role NAME, prompt TEXT, q\\n"
    )
    sys.stderr.flush()

    offset = 0
    for raw in sys.stdin:
        line = raw.rstrip("\\n")
        if not line:
            continue
        record(event="stdin", line=line)
        if line == "q":
            if MODE == "ignore":
                time.sleep(30)
            print(
                "played_pairs=0 dropped_frames=0 underruns=0 device_errors=0 "
                "prompt_updates=0 offset_ms=%d" % offset
            )
            sys.stdout.flush()
            return 0
        if line == "+":
            offset += 5
            sys.stderr.write("offset_ms=%d\\n" % offset)
        elif line == "-":
            offset -= 5
            sys.stderr.write("offset_ms=%d\\n" % offset)
        elif line.startswith("role "):
            sys.stderr.write("role=%s\\n" % line[5:])
        elif line.startswith("prompt "):
            sys.stderr.write("style updated\\n")
        sys.stderr.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def write_fake(path: Path, log: Path, mode: str = "normal") -> Path:
    path.write_text(FAKE_TEMPLATE.format(mode=mode, log=str(log)), encoding="utf-8")
    path.chmod(0o755)
    return path


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class Harness:
    def __init__(self, tmp: Path, fake: Path, web_root: Path, stop_timeout: float = 2.0) -> None:
        self.app = server.Mrt3Session(
            cli=fake,
            cwd=tmp,
            web_root=web_root,
            stop_timeout=stop_timeout,
            device_timeout=5.0,
        )
        self.server = server.Mrt3HTTPServer(("127.0.0.1", 0), self.app)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )

    def __enter__(self) -> "Harness":
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.app.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5.0)

    @property
    def host_header(self) -> str:
        return f"127.0.0.1:{self.port}"

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), data
        finally:
            connection.close()

    def json(
        self,
        method: str,
        path: str,
        payload: object | None = None,
        *,
        headers: dict[str, str] | None = None,
        raw_body: bytes | None = None,
    ) -> tuple[int, Any]:
        request_headers = {"Content-Type": "application/json"}
        if headers:
            request_headers.update(headers)
        body = raw_body
        if body is None and payload is not None:
            body = json.dumps(payload).encode("utf-8")
        status, _, data = self.request(method, path, body=body, headers=request_headers)
        try:
            decoded = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            decoded = data.decode("utf-8", "replace")
        return status, decoded

    def status(self) -> dict[str, Any]:
        status, payload = self.json("GET", "/api/status")
        assert status == 200, payload
        return payload


def wait_until(predicate, timeout: float = 5.0, interval: float = 0.02, message: str = ""):
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except AssertionError as exc:  # let retry helpers raise lazily
            last_error = exc
        time.sleep(interval)
    detail = f": {last_error}" if last_error else ""
    raise AssertionError(message or f"condition not met within {timeout}s{detail}")


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def stdin_lines(path: Path) -> list[str]:
    return [event["line"] for event in read_log(path) if event.get("event") == "stdin"]


def invocations(path: Path) -> list[list[str]]:
    return [event["argv"] for event in read_log(path) if event.get("event") == "invoke"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class ServerTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

        self.log = self.tmp / "fake.log"
        self.fake = write_fake(self.tmp / "fake_mrt3.py", self.log, "normal")
        self.fake_fail = write_fake(self.tmp / "fake_mrt3_fail.py", self.log, "fail")
        self.fake_ignore = write_fake(self.tmp / "fake_mrt3_ignore.py", self.log, "ignore")

        self.web_root = self.tmp / "web"
        (self.web_root / "css").mkdir(parents=True)
        (self.web_root / "js").mkdir(parents=True)
        (self.web_root / "index.html").write_text(
            "<!doctype html><title>MRT3</title><link rel=stylesheet href=/css/app.css>"
            "<script src=/js/app.js></script>",
            encoding="utf-8",
        )
        (self.web_root / "css" / "app.css").write_text("body{}\n", encoding="utf-8")
        (self.web_root / "js" / "app.js").write_text("console.log('mrt3');\n", encoding="utf-8")

        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)

    def harness(self, fake: Path | None = None, *, stop_timeout: float = 2.0) -> Harness:
        return self._stack.enter_context(
            Harness(self.tmp, fake or self.fake, self.web_root, stop_timeout=stop_timeout)
        )

    def start(self, harness: Harness, **overrides) -> tuple[int, Any]:
        payload = {
            "prompt": "warm upright bass",
            "role": "bass",
            "input_device": "Mic A",
            "output_device": "Speakers",
            "mono": False,
            "dry_wet": 1.0,
            "offset_ms": 0,
        }
        payload.update(overrides)
        return harness.json("POST", "/api/start", payload)

    def wait_running(self, harness: Harness) -> dict[str, Any]:
        return wait_until(
            lambda: harness.status() if harness.status()["state"] == "running" else None,
            message="server did not reach running state",
        )

    def wait_state(self, harness: Harness, state: str, timeout: float = 5.0) -> dict[str, Any]:
        return wait_until(
            lambda: harness.status() if harness.status()["state"] == state else None,
            timeout=timeout,
            message=f"server did not reach {state} state",
        )

    # -- status / devices ------------------------------------------------

    def test_initial_status_is_stopped_without_launching_cli(self) -> None:
        harness = self.harness()
        payload = harness.status()

        self.assertEqual(payload["state"], "stopped")
        self.assertIsNone(payload["pid"])
        self.assertEqual(payload["logs"], [])
        self.assertEqual(
            payload["settings"],
            {
                "prompt": "warm upright bass",
                "role": "bass",
                "input_device": None,
                "output_device": None,
                "mono": False,
                "dry_wet": 1.0,
                "offset_ms": 0,
            },
        )
        # Constructing the session and reading status must not load the model.
        self.assertEqual(invocations(self.log), [])

    def test_devices_parses_cli_output_and_caches(self) -> None:
        harness = self.harness()
        status, payload = harness.json("GET", "/api/devices")

        self.assertEqual(status, 200)
        self.assertEqual(payload["inputs"], ["Mic A", "Mic B"])
        self.assertEqual(payload["outputs"], ["Speakers", "Headphones"])
        self.assertIsNone(payload["error"])
        self.assertEqual(len(invocations(self.log)), 1)
        self.assertEqual(invocations(self.log)[0], ["--list-devices"])

        status, payload = harness.json("GET", "/api/devices")
        self.assertEqual(status, 200)
        self.assertEqual(len(invocations(self.log)), 1, "second call should hit cache")

        status, _ = harness.json("GET", "/api/devices?refresh=1")
        self.assertEqual(status, 200)
        self.assertEqual(len(invocations(self.log)), 2)

    # -- start -----------------------------------------------------------

    def test_start_builds_expected_arguments_and_reports_running(self) -> None:
        harness = self.harness()
        status, payload = self.start(
            harness,
            prompt="tight jazz drums",
            role="drums",
            input_device="Mic B",
            output_device="Headphones",
            mono=True,
            dry_wet=0.65,
            offset_ms=25,
        )

        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "starting")
        self.assertEqual(payload["settings"]["prompt"], "tight jazz drums")
        self.assertEqual(payload["settings"]["input_device"], "Mic B")

        running = self.wait_running(harness)
        self.assertIsInstance(running["pid"], int)
        self.assertTrue(any("Running." in line for line in running["logs"]))

        argv = invocations(self.log)[0]
        self.assertEqual(argv[0], "--live")
        self.assertIn("--prompt", argv)
        self.assertEqual(argv[argv.index("--prompt") + 1], "tight jazz drums")
        self.assertEqual(argv[argv.index("--role") + 1], "drums")
        self.assertEqual(argv[argv.index("--dry-wet") + 1], "0.65")
        self.assertEqual(argv[argv.index("--offset-ms") + 1], "25")
        self.assertEqual(argv[argv.index("--input-device") + 1], "Mic B")
        self.assertEqual(argv[argv.index("--output-device") + 1], "Headphones")
        self.assertIn("--mono", argv)

    def test_start_is_rejected_while_running(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness)[0], 200)
        self.wait_running(harness)

        status, payload = self.start(harness, prompt="other")
        self.assertEqual(status, 409, payload)
        self.assertIn("cannot start", payload["error"])
        self.assertEqual(harness.status()["state"], "running")

    def test_shell_metacharacters_are_literal_arguments(self) -> None:
        harness = self.harness()
        prompt = "bass; touch pwned && echo nope"
        self.assertEqual(self.start(harness, prompt=prompt)[0], 200)
        self.wait_running(harness)

        argv = invocations(self.log)[0]
        self.assertEqual(argv[argv.index("--prompt") + 1], prompt)
        self.assertFalse((self.tmp / "pwned").exists())

    def test_start_validation(self) -> None:
        harness = self.harness()

        cases = [
            {"role": "guitar"},
            {"prompt": ""},
            {"prompt": 5},
            {"dry_wet": 2},
            {"dry_wet": "loud"},
            {"offset_ms": 401},
            {"offset_ms": -201},
            {"offset_ms": 1.5},
            {"mono": "yes"},
            {"input_device": 7},
            {"bogus": 1},
        ]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                status, payload = self.start(harness, **overrides)
                self.assertEqual(status, 400, payload)
                self.assertIn("error", payload)
                self.assertEqual(harness.status()["state"], "stopped")
        self.assertEqual(invocations(self.log), [])

    def test_start_normalizes_role_case(self) -> None:
        harness = self.harness()
        status, payload = self.start(harness, role="Bass+Drums")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["role"], "bass+drums")
        self.wait_running(harness)

    def test_process_failure_sets_error_state(self) -> None:
        harness = self.harness(self.fake_fail)
        self.assertEqual(self.start(harness)[0], 200)

        failed = self.wait_state(harness, "error")
        self.assertTrue(any("model load failed" in line for line in failed["logs"]))
        self.assertTrue(any("status=3" in line for line in failed["logs"]))
        self.assertIsNone(failed["pid"])

    def test_missing_cli_is_reported_without_crashing_server(self) -> None:
        harness = self.harness(self.tmp / "does-not-exist")
        status, payload = self.start(harness)

        self.assertEqual(status, 500, payload)
        self.assertIn("failed to launch", payload["error"])
        state = harness.status()
        self.assertEqual(state["state"], "error")
        self.assertTrue(any("failed to launch" in line for line in state["logs"]))

    # -- commands --------------------------------------------------------

    def test_commands_are_forwarded_on_stdin_and_reflected_in_status(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness, role="bass")[0], 200)
        self.wait_running(harness)

        status, payload = harness.json(
            "POST", "/api/command", {"command": "role", "value": "drums"}
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["role"], "drums")
        wait_until(lambda: "role=drums" in harness.status()["logs"])
        wait_until(lambda: "role drums" in stdin_lines(self.log))

        status, payload = harness.json(
            "POST", "/api/command", {"command": "prompt", "value": "tight jazz drums"}
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["prompt"], "tight jazz drums")
        wait_until(lambda: "prompt tight jazz drums" in stdin_lines(self.log))
        wait_until(lambda: "style updated" in harness.status()["logs"])

        # Absolute offset targets are snapped to the CLI's 5 ms grid.
        status, payload = harness.json(
            "POST", "/api/command", {"command": "offset", "value": 17}
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["offset_ms"], 15)
        wait_until(lambda: stdin_lines(self.log).count("+") >= 3)
        self.assertEqual(stdin_lines(self.log).count("+"), 3)
        wait_until(lambda: harness.status()["settings"]["offset_ms"] == 15)

        # The UI uses the CLI's +/- spelling for a single 5 ms nudge.
        status, payload = harness.json(
            "POST", "/api/command", {"command": "offset", "value": "+"}
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["offset_ms"], 20)
        wait_until(lambda: stdin_lines(self.log).count("+") >= 4)
        self.assertEqual(stdin_lines(self.log).count("+"), 4)

        status, payload = harness.json(
            "POST", "/api/command", {"command": "adjust", "value": -25}
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["offset_ms"], -5)
        wait_until(lambda: stdin_lines(self.log).count("-") >= 5)
        self.assertEqual(stdin_lines(self.log).count("-"), 5)

        status, payload = harness.json("POST", "/api/command", {"command": "+"})
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["settings"]["offset_ms"], 0)

    def test_command_validation(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness)[0], 200)
        self.wait_running(harness)

        cases = [
            {"command": "role", "value": "guitar"},
            {"command": "prompt", "value": "   "},
            {"command": "offset", "value": 999},
            {"command": "offset", "value": "5"},
            {"command": "adjust", "value": True},
            {"command": "warp", "value": 1},
            {"command": ""},
            {"command": "role", "value": "bass", "extra": True},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                status, response = harness.json("POST", "/api/command", payload)
                self.assertEqual(status, 400, response)

        status, payload = harness.json("POST", "/api/command", {"command": 5})
        self.assertEqual(status, 400, payload)

    def test_command_requires_running_process(self) -> None:
        harness = self.harness()
        status, payload = harness.json(
            "POST", "/api/command", {"command": "role", "value": "drums"}
        )
        self.assertEqual(status, 409, payload)

    def test_q_command_stops_the_process(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness)[0], 200)
        self.wait_running(harness)

        status, payload = harness.json("POST", "/api/command", {"command": "q"})
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "stopped")
        self.assertIn("q", stdin_lines(self.log))

    # -- stop ------------------------------------------------------------

    def test_stop_is_graceful_and_idempotent(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness)[0], 200)
        self.wait_running(harness)

        status, payload = harness.json("POST", "/api/stop")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "stopped")
        self.assertIsNone(payload["pid"])
        self.assertIn("q", stdin_lines(self.log))
        self.assertTrue(any("process exited status=0" in line for line in payload["logs"]))

        status, payload = harness.json("POST", "/api/stop")
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "stopped")

    def test_stop_escalates_when_cli_ignores_q(self) -> None:
        harness = self.harness(self.fake_ignore, stop_timeout=0.4)
        self.assertEqual(self.start(harness)[0], 200)
        self.wait_running(harness)

        started = time.monotonic()
        status, payload = harness.json("POST", "/api/stop")
        elapsed = time.monotonic() - started

        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "stopped")
        self.assertLess(elapsed, 5.0)
        self.assertTrue(any("terminating" in line for line in payload["logs"]))
        self.assertEqual(stdin_lines(self.log).count("q"), 1)

    def test_restart_after_stop_uses_new_settings(self) -> None:
        harness = self.harness()
        self.assertEqual(self.start(harness, role="bass", offset_ms=0)[0], 200)
        self.wait_running(harness)
        self.assertEqual(harness.json("POST", "/api/stop")[0], 200)

        status, payload = self.start(harness, role="drums", prompt="disco", offset_ms=10)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["state"], "starting")
        self.assertEqual(payload["settings"]["role"], "drums")
        self.wait_running(harness)

        latest = invocations(self.log)[-1]
        self.assertEqual(latest[latest.index("--role") + 1], "drums")
        self.assertEqual(latest[latest.index("--offset-ms") + 1], "10")

    # -- HTTP / CSRF / static -------------------------------------------

    def test_post_requires_json_content_type_and_object(self) -> None:
        harness = self.harness()

        status, _, _ = harness.request(
            "POST",
            "/api/start",
            body=b'{"prompt":"x"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)

        status, payload = harness.json("POST", "/api/start", raw_body=b"not json")
        self.assertEqual(status, 400, payload)

        status, payload = harness.json("POST", "/api/start", payload=[1, 2, 3])
        self.assertEqual(status, 400, payload)

        status, payload = harness.json(
            "POST", "/api/start", raw_body=b"x" * (server.MAX_BODY_BYTES + 1)
        )
        self.assertEqual(status, 413, payload)

    def test_csrf_origin_and_host_checks(self) -> None:
        harness = self.harness()

        status, payload = harness.json(
            "POST",
            "/api/start",
            {"prompt": "x", "role": "bass"},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403, payload)
        self.assertEqual(invocations(self.log), [])

        status, payload = harness.json(
            "POST",
            "/api/start",
            {"prompt": "x", "role": "bass"},
            headers={"Origin": "http://evil.example", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(status, 403, payload)

        good_origin = f"http://{harness.host_header}"
        status, payload = harness.json(
            "POST",
            "/api/start",
            {"prompt": "x", "role": "bass"},
            headers={"Origin": good_origin},
        )
        self.assertEqual(status, 200, payload)
        self.wait_running(harness)
        harness.json("POST", "/api/stop")

        status, payload = harness.json(
            "POST",
            "/api/start",
            {"prompt": "x", "role": "bass"},
            headers={"Origin": good_origin, "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(status, 403, payload)

        status, payload = harness.json(
            "POST",
            "/api/start",
            {"prompt": "x", "role": "bass"},
            headers={"Origin": "null"},
        )
        self.assertEqual(status, 403, payload)

        status, payload = harness.json(
            "POST", "/api/start", {"prompt": "x"}, headers={"Host": "evil.example"}
        )
        self.assertEqual(status, 403, payload)

    def test_static_files_and_security_headers(self) -> None:
        harness = self.harness()

        status, headers, body = harness.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/html"))
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("default-src", headers["Content-Security-Policy"])
        self.assertIn(b"MRT3", body)

        status, headers, body = harness.request("GET", "/css/app.css")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/css"))
        self.assertIn(b"body", body)

        status, headers, body = harness.request("GET", "/js/app.js")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("text/javascript"))
        self.assertIn(b"mrt3", body)

        status, _, _ = harness.request("GET", "/missing.js")
        self.assertEqual(status, 404)

        # Traversal attempts must not escape the web root.
        for path in ("/../server.py", "/%2e%2e/server.py", "/css/../../server.py"):
            with self.subTest(path=path):
                status, _, body = harness.request("GET", path)
                self.assertEqual(status, 404)
                self.assertNotIn(b"class Mrt3Session", body)

    def test_api_responses_are_json_and_no_store(self) -> None:
        harness = self.harness()

        status, headers, body = harness.request("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(headers["Content-Type"].startswith("application/json"))
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertIn("state", json.loads(body))

        status, payload = harness.json("GET", "/api/nope")
        self.assertEqual(status, 404)
        self.assertIn("error", payload)

    def test_head_requests_do_not_have_bodies(self) -> None:
        harness = self.harness()
        status, headers, body = harness.request("HEAD", "/")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertGreater(int(headers["Content-Length"]), 0)

    def test_unknown_host_is_rejected(self) -> None:
        harness = self.harness()
        status, payload = harness.json("GET", "/api/status", headers={"Host": "other.example"})
        self.assertEqual(status, 403, payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
