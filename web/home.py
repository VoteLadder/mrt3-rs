"""Share one MRT3 session directly between the desktop and its home subnet."""
import argparse
import ipaddress
import signal
import threading
from typing import cast

from server import Mrt3HTTPServer, Mrt3Session, RequestHandler


from datetime import datetime
from pathlib import Path
import re
import subprocess
from server import ValidationError, build_settings, HTTPError, ConflictError

TAKES = Path(__file__).resolve().parents[1] / 'recordings'
NAME = re.compile(r'band-\d{8}-\d{6}-(?:demo|\d{6})\.wav')

class BandSession(Mrt3Session):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._settings['dry_wet'] = 0.5

    gate_db = -38
    probing = False
    record = False

    def probe(self, data):
        with self._lock:
            if self.probing or self._run is not None:
                raise ConflictError('Stop the band before testing')
            replay = data.pop('replay', False)
            if type(replay) is not bool:
                raise ValidationError('Invalid replay option')
            args = super()._build_command(build_settings(data, self._settings))
            if replay:
                args.append('--replay-mic')
            self.probing = True
            self.level = None
        try:
            proc = subprocess.Popen(args + ['--check-mic'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, cwd=self.cwd, start_new_session=True)
            def meter():
                assert proc.stderr is not None
                for line in proc.stderr:
                    match = re.fullmatch(r'input_db=(-?\d+) gate=waiting', line.strip())
                    if match:
                        with self._lock:
                            self.level = int(match[1])
            reader = threading.Thread(target=meter, daemon=True)
            reader.start()
            try:
                out, _ = proc.communicate(timeout=18)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
            reader.join(timeout=1)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, args)
            frames, noise, peak, sustained = map(float, out.strip().splitlines()[-1].split())
            return dict(frames=int(frames), noise=noise, peak=peak, sustained=sustained)
        finally:
            with self._lock:
                self.probing = False
                self.level = None
    level = None
    gate_open = False

    def _observe_locked(self, text):
        match = re.fullmatch(r'input_db=(-?\d+) gate=(open|waiting)', text)
        if match:
            self.level = int(match[1])
            self.gate_open = match[2] == 'open'
        else:
            super()._observe_locked(text)

    def status(self):
        with self._lock:
            result = super().status()
            live = result['state'] == 'running'
            return dict(result, gate_db=self.gate_db, probing=self.probing,
                        input_db=self.level if live or self.probing else None,
                        gate_open=live and self.gate_open)

    def devices(self, *, refresh=False):
        result = super().devices(refresh=refresh)
        labels = {}
        for kind, key in (('SOURCE', 'input'), ('SINK', 'output')):
            try:
                info = subprocess.run(['wpctl', 'inspect', f'@DEFAULT_AUDIO_{kind}@'], capture_output=True,
                                      text=True, timeout=3).stdout
                name = re.search(r'node\.description = "([^"]+)"', info)
                channels = re.search(r'audio\.channels = "(\d+)"', info)
            except (OSError, subprocess.SubprocessError):
                name = channels = None
            if name:
                labels[key] = name[1]
                if channels:
                    labels[key + '_channels'] = int(channels[1])
        return dict(result, system=labels)

    def start(self, payload=None):
        with self._lock:
            if self.probing or self._run is not None:
                raise ConflictError('Microphone is busy')
            data = dict(payload or {})
            threshold = data.pop('gate_db', -38)
            if type(threshold) is not int or not -60 <= threshold <= -20:
                raise ValidationError('Invalid threshold')
            self.gate_db = threshold
            enabled = data.pop('record', False)
            if not isinstance(enabled, bool):
                raise ValidationError('Expected a recording switch')
            self.record = enabled
            try:
                return super().start(data)
            finally:
                self.record = False

    def _build_command(self, settings):
        self.level = None
        self.gate_open = False
        cmd = super()._build_command(settings)
        if self.record:
            TAKES.mkdir(exist_ok=True)
            cmd += ['--record', str(TAKES / datetime.now().strftime('band-%Y%m%d-%H%M%S-%f.wav'))]
        return cmd


class HomeHandler(RequestHandler):
    def do_GET(self):
        if not self._host_ok():
            return
        if self.path == '/api/takes':
            names = sorted((p.name for p in TAKES.glob('band-*.wav') if NAME.fullmatch(p.name) and not p.is_symlink()), reverse=True)
            self._json(200, {'files': names})
            return
        if not self.path.startswith('/takes/'):
            return super().do_GET()
        name = self.path[7:]
        path = TAKES / name
        if not NAME.fullmatch(name) or path.is_symlink() or not path.is_file():
            return self._error(404, 'Unknown take')
        with path.open('rb') as audio:
            size = path.stat().st_size
            start, end = 0, size-1
            span = self.headers.get('Range')
            if span:
                m = re.fullmatch(r'bytes=(\d{1,15})-(\d{0,15})', span)
                if not m:
                    return self._error(416, 'Invalid range')
                start = int(m[1])
                end = min(end, int(m[2] or end))
                if start > end:
                    return self._error(416, 'Invalid range')
            self.send_response(206 if span else 200)
            if span:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Type','audio/wav')
            self.send_header('Cache-Control','no-store')
            left = end-start+1
            self.send_header('Content-Length',str(left))
            self.end_headers()
            audio.seek(start)
            while left:
                block = audio.read(min(left,65536))
                if not block:
                    break
                self.wfile.write(block)
                left -= len(block)

    timeout = 12

    def _host_ok(self):
        hosts = self.headers.get_all('Host') or []
        if len(hosts) != 1 or hosts[0].lower() not in cast(HomeServer, self.server).authorities:
            self.close_connection = True
            self._error(403, 'Wrong address')
            return False
        return True

    def _serve_static(self, url_path: str) -> None:
        if url_path in ('/', '/index.html', '/style.css', '/app.js', '/favicon.svg'):
            super()._serve_static(url_path)
        else:
            self._error(404, 'Not found')

    def do_POST(self):
        if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length') or []) != 1:
            self.close_connection = True
            self._error(400, 'Expected one content length')
            return
        if self.path == '/api/mic-test':
            if not self._host_ok() or not self._origin_ok():
                return
            try:
                self._json(200, cast(BandSession,self._app()).probe(self._read_json()))
            except HTTPError as exc:
                self._error(exc.status,exc.message)
            except ValidationError as exc:
                self._error(400,str(exc))
            except ConflictError as exc:
                self._error(409,str(exc))
            except (OSError,subprocess.SubprocessError,ValueError,IndexError):
                self._error(503,'No usable input. Check the selected devices and microphone mute switch.')
            return
        super().do_POST()


class HomeServer(Mrt3HTTPServer):
    def __init__(self, address, app, network):
        super().__init__(address, app)
        self.RequestHandlerClass = HomeHandler
        self.network = network
        hosts = self.allowed_hosts if network.is_loopback else {address[0]}
        self.authorities = {f'{host}:{self.server_port}' for host in hosts}

    def verify_request(self, request, client_address):
        return ipaddress.ip_address(client_address[0]) in self.network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lan', required=True, type=ipaddress.IPv4Interface)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    if not any(args.lan.network.subnet_of(ipaddress.ip_network(cidr)) for cidr in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')):
        parser.error('Expected a private IPv4 address with home subnet prefix')
    app = BandSession()
    finished = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: finished.set())
    with HomeServer(('127.0.0.1', args.port), app, ipaddress.ip_network('127.0.0.0/8')) as desk, \
         HomeServer((str(args.lan.ip), args.port), app, args.lan.network) as lan:
        for host in (desk, lan):
            threading.Thread(target=host.serve_forever, daemon=True).start()
        print(f'MRT3 home controls: http://{args.lan.ip}:{args.port}/', flush=True)
        finished.wait()
        for host in (desk, lan):
            host.shutdown()
        app.stop()


if __name__ == '__main__':
    main()
