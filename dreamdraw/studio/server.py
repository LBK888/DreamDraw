"""Local web studio. Listens on 127.0.0.1 only; no file serving, uploads or external calls."""
import json
import math
import re
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).parent
DEFAULT_PORT = 8765
GUIDANCE_OPTIONS = [1, 2, 3, 4.5, 6, 8]
MAX_BODY = 8192
KEEP_EXPORTS = 16


def health(engine):
    return {
        'ready': True,
        'model': engine.name,
        'model_sha256': engine.digest,
        'device': engine.device,
        'default_steps': engine.default_steps,
        'minimum_steps': 4,
        'maximum_steps': 200,
        'step_presets': [30, 60],
        'guidance_options': GUIDANCE_OPTIONS,
        'default_guidance': engine.cfg,
        'detail_levels': engine.levels,
        'candidates': engine.candidates,
        'fit_frame': engine.fit_frame,
    }


def read_request(body):
    """Validated generation options from a JSON body (ValueError on bad input)."""
    request = json.loads(body)
    if not isinstance(request, dict):
        raise ValueError('Request must be a JSON object')
    prompt, seed = request.get('prompt'), str(request.get('seed', '1'))
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1000 or not 1 <= len(seed) <= 128:
        raise ValueError('Prompt must be 1-1000 characters and seed 1-128 characters')
    guidance = request.get('guidance')
    if guidance is not None:
        if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or not 0 <= guidance <= 8:
            raise ValueError('Guidance must be between 0 and 8')
        guidance = float(guidance)
    steps = request.get('steps')
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or not 4 <= steps <= 200):
        raise ValueError('Steps must be an integer within 4..200')
    level = request.get('level')
    if level is not None and (isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 2):
        raise ValueError('Detail level must be 0, 1 or 2 (or omitted for automatic)')
    return dict(prompt=prompt, seed=seed, steps=steps, cfg=guidance, level=level)


def create_server(engine, port=4174):
    busy = threading.Lock()
    exports, export_lock = OrderedDict(), threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, code, body, content_type='application/json; charset=utf-8', filename=None):
            data = body.encode('utf-8') if isinstance(body, str) else json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            if filename:
                self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def local_host(self):
            port = self.server.server_port
            return self.headers.get('Host') in (f'127.0.0.1:{port}', f'localhost:{port}')

        def do_GET(self):
            if not self.local_host():
                return self.send(403, {'error': 'Invalid host'})
            path = urlsplit(self.path).path
            match = re.fullmatch(r'/api/export/([0-9a-f]{32})\.(svg|json)', path)
            if match:
                key, kind = match.groups()
                with export_lock:
                    item = exports.get(key)
                if item is None:
                    return self.send(404, {'error': 'This export has expired; please generate again.'})
                content_type = 'image/svg+xml; charset=utf-8' if kind == 'svg' else 'application/json; charset=utf-8'
                return self.send(200, item[kind], content_type, filename=f'dreamdraw.{kind}')
            if path == '/':
                return self.send(200, (HERE/'ui.html').read_text(encoding='utf-8'), 'text/html; charset=utf-8')
            if path == '/ui.js':
                return self.send(200, (HERE/'ui.js').read_text(encoding='utf-8'), 'text/javascript; charset=utf-8')
            if path == '/api/health':
                return self.send(200, health(engine))
            return self.send(404, {'error': 'Not found'})

        def do_POST(self):
            # Read the bounded body before rejecting: on Windows, closing a socket with unread
            # body bytes can reset an otherwise valid error reply.
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY:
                    raise ValueError
                self.connection.settimeout(5)
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError
            except (ValueError, TimeoutError):
                return self.send(400, {'error': 'Invalid or incomplete request body'})
            port = self.server.server_port
            if not self.local_host() or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
                return self.send(403, {'error': 'Local origin required'})
            if urlsplit(self.path).path != '/api/generate':
                return self.send(404, {'error': 'Not found'})
            if self.headers.get_content_type() != 'application/json':
                return self.send(415, {'error': 'JSON required'})
            try:
                options = read_request(body)
            except (ValueError, TypeError) as exc:
                return self.send(400, {'error': str(exc)})
            if not busy.acquire(blocking=False):
                return self.send(409, {'error': 'Another drawing is in progress; please wait.'})
            try:
                started = time.perf_counter()
                prompt, seed = options.pop('prompt'), options.pop('seed')
                drawing, svg, timing = engine.generate(prompt, seed, options.pop('steps'), **options)
                timing['server_request_ms'] = (time.perf_counter()-started)*1000
                response = {'svg': svg, 'drawing': drawing.to_dict(), 'timings': timing, 'model': engine.name}
                key = uuid.uuid4().hex
                with export_lock:
                    exports[key] = {'svg': svg, 'json': json.dumps(response, ensure_ascii=False, allow_nan=False, indent=2)}
                    while len(exports) > KEEP_EXPORTS:
                        exports.popitem(last=False)
                response['exports'] = {kind: f'/api/export/{key}.{kind}' for kind in ('svg', 'json')}
                self.send(200, response)
            except ValueError as exc:
                self.send(422, {'error': str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                self.send(500, {'error': 'Generation failed; see the server log.'})
            finally:
                busy.release()

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def serve(engine, port=None, open_browser=True):
    """port=None: DEFAULT_PORT, or any free port if that one is taken or reserved."""
    if port is not None and not 1024 <= port <= 65535:
        raise ValueError('Port must be within 1024..65535')
    try:
        server = create_server(engine, port or DEFAULT_PORT)
    except OSError as exc:
        if port is not None:
            raise SystemExit(f'Cannot listen on 127.0.0.1:{port} ({exc.strerror or exc}); try another --port')
        server = create_server(engine, 0)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'DreamDraw studio ready: {url}  (Ctrl+C to stop)', flush=True)
    if open_browser:
        threading.Timer(.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
